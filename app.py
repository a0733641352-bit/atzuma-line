import csv, html, io, logging, os, re, secrets, tempfile, threading
from urllib.parse import parse_qs
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx, psycopg
from faster_whisper import WhisperModel
from rapidfuzz import fuzz, process
from fastapi import Body, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, PlainTextResponse
from pyluach import dates
from starlette.concurrency import run_in_threadpool

# Safe operational diagnostics. Never log query values, form values, headers, phone numbers,
# call IDs, recordings, authentication secrets, or personal data.
logging.getLogger("uvicorn.access").disabled = True
logger = logging.getLogger("atzuma")
logger.setLevel(logging.INFO)

_found = {}
TZ = ZoneInfo("Asia/Jerusalem")
SECRET = os.getenv("API_SECRET", "").strip()
ADMIN = os.getenv("ADMIN_KEY", "").strip()
DB = os.getenv("DATABASE_URL", "").strip()
MAX_PER_PHONE = 1  # חתימה אחת לכל מספר טלפון
MONTHS = "ינואר פברואר מרץ אפריל מאי יוני יולי אוגוסט ספטמבר אוקטובר נובמבר דצמבר".split()
PETITION = (Path(__file__).parent / "petition.txt").read_text(encoding="utf-8")
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

@app.middleware("http")
async def safe_request_diagnostics(request: Request, call_next):
    started = __import__("time").monotonic()
    request_id = secrets.token_hex(6)
    path = request.url.path
    is_ivr = path in ("/yemot", "/report")
    if is_ivr:
        # Preserve query parameters for the handler, but remove them from Uvicorn access logs.
        query = dict(request.query_params)
        request.scope.setdefault("state", {})["yemot_query_params"] = query
        request.scope["query_string"] = b""
        request.scope["state"]["diagnostic_request_id"] = request_id
        logger.info("ivr_request_start id=%s method=%s path=%s content_type=%s query_keys=%s",
                    request_id, request.method, path,
                    request.headers.get("content-type", "none"),
                    ",".join(sorted(str(k)[:40] for k in query.keys())[:40]) or "none")
    try:
        response = await call_next(request)
        elapsed_ms = round((__import__("time").monotonic() - started) * 1000)
        if is_ivr:
            logger.info("ivr_request_end id=%s method=%s path=%s status=%s elapsed_ms=%s",
                        request_id, request.method, path, response.status_code, elapsed_ms)
        return response
    except Exception as exc:
        elapsed_ms = round((__import__("time").monotonic() - started) * 1000)
        logger.error("request_exception id=%s method=%s path=%s error_type=%s elapsed_ms=%s",
                     request_id, request.method, path, type(exc).__name__, elapsed_ms)
        raise
YEMOT_TOKEN = os.environ["YEMOT_TOKEN"]
STREETS = list(dict.fromkeys(
    x.strip() for x in (Path(__file__).parent / "streets.txt").read_text(encoding="utf-8-sig").splitlines()
    if x.strip() and "B144" not in x and "מפות" not in x))
LOCK = threading.Lock()
_model = None


def transcribe(path, hint):
    """מוריד הקלטה מימות המשיח ומתמלל אותה"""
    global _model
    if not path.lower().endswith(".wav"):
        path += ".wav"
    r = httpx.get("https://www.call2all.co.il/ym/api/DownloadFile", timeout=15,
                  params={"token": YEMOT_TOKEN, "path": "ivr2:/" + path.split(":")[-1].lstrip("/")})
    r.raise_for_status()
    if r.content[:4] != b"RIFF":
        raise ValueError("לא התקבל קובץ שמע")
    with LOCK, tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(r.content)
        f.flush()
        _model = _model or WhisperModel(os.getenv("WHISPER_MODEL", "base"), device="cpu",
                                        compute_type="int8", cpu_threads=1)
        parts, _ = _model.transcribe(f.name, language="he", beam_size=1, initial_prompt=hint)
        return " ".join(x.text.strip() for x in parts).strip(" .,!?")


def matches(heard):
    text = re.sub(r"^(רחוב|ברחוב|שדרות|סמטת)\s+", "", heard)
    found = process.extract(text, STREETS, scorer=fuzz.WRatio, limit=3, score_cutoff=60)
    return [m[0] for m in found]


def fill_names():
    """תמלול השמות אחרי סיום השיחה"""
    with db() as c:
        rows = c.execute("SELECT call_id,first_rec,last_rec FROM signers WHERE first_name=''").fetchall()
    for call_id, first, last in rows:
        try:
            a = transcribe(first, "שם פרטי")
            b = transcribe(last, "שם משפחה")
            with db() as c:
                c.execute("UPDATE signers SET first_name=%s,last_name=%s WHERE call_id=%s", (a, b, call_id))
        except Exception as e:
            print("transcribe failed", call_id, type(e).__name__)


def ask(msg, var, keys="1.2", digits=1):
    return f"read={say(msg)}={var},no,{digits},1,10,No,yes,yes,,{keys},,,,"


def record(msg, var, name):
    return f"read={say(msg)}={var},no,record,/Atzuma,{name},,,,1,15"


def valid_yemot_secret(params):
    """מקבל את סוד האימות גם אם ימות העבירה את שם הפרמטר באותיות שונות."""
    if not SECRET:
        print("API_SECRET is not configured")
        return False

    values = {str(k).lower(): str(v) for k, v in params.items()}
    supplied = values.get("secret") or values.get("api_secret") or values.get("apisecret")

    # בחלק מההגדרות הפרמטר הנוסף עשוי להגיע כערך api_add_0.
    if not supplied:
        extra = values.get("api_add_0") or values.get("apiadd_0") or ""
        if extra:
            parsed = parse_qs(extra.lstrip("?"), keep_blank_values=True)
            supplied = (parsed.get("secret") or parsed.get("api_secret") or
                        parsed.get("apisecret") or [""])[0]

    return bool(supplied) and secrets.compare_digest(supplied.strip(), SECRET)


def db():
    return psycopg.connect(DB)


@app.on_event("startup")
def init():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS signers(
            call_id text PRIMARY KEY, phone text NOT NULL,
            first_name text DEFAULT '', last_name text DEFAULT '',
            street text, house text, first_rec text, last_rec text, street_rec text,
            hebrew_date text, signed_at timestamptz DEFAULT now())""")


def clean(text):
    """תווים ששוברים את תחביר ימות המשיח"""
    return " ".join(re.sub(r"[.\-\"'&|=,/]", " ", text).split())


# מספרי קבצים שהועלו, לדוגמה: 000,001,002
RECORDED = {x.strip() for x in os.getenv("RECORDED", "").split(",") if x.strip()}
PROMPTS = {line: f"{n:03d}" for n, line in enumerate(['שלום וברכה הגעתם לקו החתימה על העצומה לשמירת השבת ברחובות בני ברק', 'לשמיעת העצומה המתינו על הקו לחתימה הקישו 1 ליציאה הקישו 2', 'להצטרפות לדרישה הקישו 1 ליציאה הקישו 2', 'לצורך העצומה יישמרו מספר הטלפון ההקלטות ותמלולן', 'אמרו לאחר הצליל את שמכם הפרטי בלבד ובסיום הקישו סולמית', 'כעת אמרו את שם המשפחה ובסיום הקישו סולמית', 'אמרו את שם הרחוב או השכונה שבה אתם גרים ובסיום הקישו סולמית', 'לא זיהינו את שם הרחוב אמרו אותו שוב לאט ובבירור ובסיום הקישו סולמית', 'להקלטה מחדש הקישו 0', 'הקישו את מספר הבית ובסיום הקישו סולמית', 'בחתימתי אני מצטרף לדרישה שבעצומה', 'לאישור אני מאשר הקישו 1 לביטול הקישו 2', 'חתימתכם נקלטה בהצלחה', 'תודה רבה ויהי רצון שנזכה לשמירת השבת כהלכתה', 'תודה ושלום', 'ממספר זה כבר חתמו על העצומה', 'לא ניתן לחתום ממספר חסוי', 'התקשרו שוב ממספר מזוהה', 'החתימה בוטלה תודה ושלום', 'חתימתכם כבר נקלטה'], 1)}


def say(text):
    """קריינות שהועלתה (f) אם קיימת, אחרת הקראה ממוחשבת (t)"""
    if "000" in RECORDED:
        text = text.replace(PETITION.strip(), "§")
    out = []
    for line in filter(None, map(clean, text.splitlines())):
        num = "000" if line == "§" else PROMPTS.get(line)
        out.append(f"f-/Atzuma/prompts/{num}" if num in RECORDED else "t-" + line)
    # ימות המשיח דורשת תו פיסוק בסוף טקסט TTS שמוחזר מתשובת API.
    # clean() מסיר סימני פיסוק, לכן מוסיפים נקודה לקטע TTS האחרון לאחר הניקוי.
    if out and out[-1].startswith("t-"):
        out[-1] += "."
    return ".".join(out)


def count_line():
    with db() as c:
        n = c.execute("SELECT count(*) FROM signers").fetchone()[0]
    return "עד כה חתם משתתף אחד בעצומה" if n == 1 else f"עד כה השתתפו {n} חותמים בעצומה"


def bye(text):
    return f"id_list_message={say(text)}&go_to_folder=hangup"


def handle(p):
    now = datetime.now(TZ)
    phone, call_id = p.get("ApiPhone", ""), re.sub(r"\W", "", p.get("ApiCallId", ""))[:40]
    if not phone.isdigit() or len(phone) < 9 or not call_id:
        return bye("לא ניתן לחתום ממספר חסוי\nהתקשרו שוב ממספר מזוהה")

    with db() as c:
        if c.execute("SELECT 1 FROM signers WHERE call_id=%s", (call_id,)).fetchone():
            return bye("חתימתכם כבר נקלטה\n" + count_line())
        used = c.execute("SELECT count(*) FROM signers WHERE phone=%s", (phone,)).fetchone()[0]
    if used >= MAX_PER_PHONE:
        return bye("ממספר זה כבר חתמו על העצומה\n" + count_line())

    if "go" not in p:
        msg = say("שלום וברכה הגעתם לקו החתימה על העצומה לשמירת השבת ברחובות בני ברק\n"
                  "לשמיעת העצומה המתינו על הקו לחתימה הקישו 1 ליציאה הקישו 2\n" + PETITION +
                  "\nלהצטרפות לדרישה הקישו 1 ליציאה הקישו 2")
        return f"read={msg}=go,no,1,1,10,No,yes,yes,,1.2,,,,"
    if p["go"] != "1":
        return bye("תודה ושלום")

    if "first" not in p:
        return record("לצורך העצומה יישמרו מספר הטלפון ההקלטות ותמלולן\n"
                      "אמרו לאחר הצליל את שמכם הפרטי בלבד ובסיום הקישו סולמית", "first", call_id + "a")
    if "last" not in p:
        return record("כעת אמרו את שם המשפחה ובסיום הקישו סולמית", "last", call_id + "b")

    street, rec = "", ""
    for i in (1, 2, 3):
        rv, cv = f"rec{i}", f"pick{i}"
        if rv not in p:
            intro = "לא זיהינו את שם הרחוב אמרו אותו שוב לאט ובבירור" if i > 1 and not _found.get(rec) else "אמרו את שם הרחוב או השכונה שבה אתם גרים"
            return record(intro + " ובסיום הקישו סולמית",
                          rv, f"{call_id}s{i}")
        rec = p[rv]
        if p.get(cv) == "0":
            continue
        # התוצאות חוזרות בבקשה הבאה, לכן שומרים אותן ולא מתמללים שוב
        if rec not in _found:
            try:
                _found[rec] = matches(transcribe(rec, "רחוב בבני ברק: רבי עקיבא, חזון איש, ירושלים"))
            except Exception as e:
                print("street failed", type(e).__name__, getattr(getattr(e, "response", None), "status_code", ""))
                _found[rec] = None  # תקלה טכנית
        options = _found[rec]
        if options is None:
            break  # ממשיכים למספר הבית, ההקלטה נשמרת
        if not options:
            continue  # מקליטים שוב בלי צורך בהקשה
        keys = [str(n) for n in range(len(options) + 1)]
        if cv not in p:
            menu = "\n".join(f"ל{clean(o)} הקישו {n}" for n, o in enumerate(options, 1))
            return ask(menu + "\nלהקלטה מחדש הקישו 0", cv, ".".join(keys))
        if p[cv] in keys:
            street = options[int(p[cv]) - 1]
        break

    if "house" not in p:
        return ask("הקישו את מספר הבית ובסיום הקישו סולמית", "house", "", 4)

    heb = dates.GregorianDate(now.year, now.month, now.day).to_heb().hebrew_date_string()
    if "ok" not in p:
        msg = say(f"היום {heb}\n{now.day} ב{MONTHS[now.month - 1]} {now.year}\n"
                  "בחתימתי אני מצטרף לדרישה שבעצומה\n"
                  "לאישור אני מאשר הקישו 1 לביטול הקישו 2")
        return f"read={msg}=ok,no,1,1,10,No,yes,yes,,1.2,,,,"
    if p["ok"] != "1":
        return bye("החתימה בוטלה תודה ושלום")

    with db() as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (phone,))
        if c.execute("SELECT count(*) FROM signers WHERE phone=%s", (phone,)).fetchone()[0]:
            dup = True
        else:
            dup = False
            c.execute("INSERT INTO signers(call_id,phone,street,house,first_rec,last_rec,street_rec,hebrew_date) "
                  "VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                      (call_id, phone, street, p["house"], p["first"], p["last"], rec, heb))
    if dup:
        return bye("ממספר זה כבר חתמו על העצומה\n" + count_line())
    start_backup()
    return bye("חתימתכם נקלטה בהצלחה\nתודה רבה ויהי רצון שנזכה לשמירת השבת כהלכתה\n" + count_line())


async def _read_ivr_params(request: Request):
    # GET query and POST form are both supported; values stay in memory only.
    p = dict(request.scope.get("state", {}).get("yemot_query_params", request.query_params))
    if request.method == "POST":
        form = await request.form()
        p.update({str(k): str(v) for k, v in form.items()})
    return p


@app.api_route("/yemot", methods=["GET", "POST"])
async def yemot(request: Request):
    request_id = request.scope.get("state", {}).get("diagnostic_request_id", "unknown")
    try:
        p = await _read_ivr_params(request)
    except Exception as exc:
        logger.error("ivr_body_parse_failed id=%s error_type=%s", request_id, type(exc).__name__)
        return PlainTextResponse("bad request", 400)

    valid = valid_yemot_secret(p)
    keys = ",".join(sorted(str(k)[:40] for k in p.keys())[:40]) or "none"
    if not valid:
        logger.warning("ivr_auth_rejected id=%s path=/yemot method=%s keys=%s",
                       request_id, request.method, keys)
        return PlainTextResponse("forbidden", 403)

    logger.info("ivr_auth_accepted id=%s path=/yemot method=%s keys=%s has_phone=%s has_call_id=%s",
                request_id, request.method, keys,
                bool(p.get("ApiPhone") or p.get("Phone")),
                bool(p.get("ApiCallId")))
    if p.get("hangup") == "yes":
        return PlainTextResponse("ok")
    try:
        answer = await run_in_threadpool(handle, p)
        logger.info("ivr_handler_completed id=%s response_chars=%s", request_id, len(answer))
        return PlainTextResponse(answer)
    except Exception as exc:
        logger.error("ivr_handler_failed id=%s error_type=%s", request_id, type(exc).__name__)
        return PlainTextResponse("temporary server error", 500)


@app.get("/health")
def health():
    # Liveness only: does not expose configuration, credentials, or database contents.
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


def today():
    n = datetime.now(TZ)
    heb = dates.GregorianDate(n.year, n.month, n.day).to_heb().hebrew_date_string()
    return heb, f"{heb}, {n.day} ב{MONTHS[n.month - 1]} {n.year}"


@app.get("/info")
def info():
    return {"date": today()[1], "streets": STREETS}


@app.post("/sign")
def sign(data: dict = Body(...)):
    def reply(text, code=400):
        return JSONResponse({"message": text}, code)

    d = {k: str(data.get(k, "")).strip() for k in ("first", "last", "street", "house", "phone", "website", "agree")}
    phone = re.sub(r"[\s-]", "", d["phone"])
    if d["website"] or d["agree"] != "on":
        return reply("החתימה לא נקלטה")
    if not (0 < len(d["first"]) <= 30 and 0 < len(d["last"]) <= 30
            and 0 < len(d["street"]) <= 60 and 0 < len(d["house"]) <= 6):
        return reply("נא למלא את כל השדות")
    if not re.fullmatch(r"0[0-9]{8,9}", phone):
        return reply("מספר הטלפון אינו תקין")
    with db() as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (phone,))
        if c.execute("SELECT count(*) FROM signers WHERE phone=%s", (phone,)).fetchone()[0] >= MAX_PER_PHONE:
            return reply("ממספר זה כבר חתמו על העצומה")
        c.execute("INSERT INTO signers(call_id,phone,first_name,last_name,street,house,hebrew_date) "
                  "VALUES(%s,%s,%s,%s,%s,%s,%s)",
                  ("web" + secrets.token_hex(12), phone, d["first"], d["last"], d["street"], d["house"], today()[0]))
    start_backup()
    return reply("חתימתכם נקלטה בהצלחה. תודה רבה! " + count_line(), 200)


@app.get("/check")
def check(key: str = "", path: str = ""):
    """בדיקת תמלול להקלטה קיימת"""
    if not secrets.compare_digest(key.encode(), ADMIN.encode()):
        return PlainTextResponse("forbidden", 403)
    try:
        heard = transcribe(path, "רחוב בבני ברק")
        return {"heard": heard, "matches": matches(heard), "streets_loaded": len(STREETS)}
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        msg = str(e) if isinstance(e, ValueError) else ""
        return {"error": type(e).__name__, "status": status, "detail": msg, "streets_loaded": len(STREETS)}


@app.get("/export")
def export(key: str = ""):
    if not secrets.compare_digest(key.encode(), ADMIN.encode()):
        return PlainTextResponse("forbidden", 403)
    threading.Thread(target=fill_names, daemon=True).start()  # השלמת תמלולים חסרים
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["טלפון", "שם פרטי", "משפחה", "רחוב", "בית", "הקלטת שם", "הקלטת משפחה",
                "הקלטת רחוב", "תאריך עברי", "מועד"])
    with db() as c:
        for row in c.execute("SELECT phone,first_name,last_name,street,house,first_rec,last_rec,"
                             "street_rec,hebrew_date,signed_at FROM signers ORDER BY signed_at"):
            cells = [str(v or "") for v in row[:-1]]
            cells = ["'" + v if v.startswith(("=", "+", "-", "@")) else v for v in cells]
            cells[0] = '="%s"' % row[0]
            w.writerow(cells + [row[-1].astimezone(TZ).strftime("%d/%m/%Y %H:%M")])
    return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=signatures.csv"})


# ---------- יומן שבת: דיווחי תושבים על כניסת רכבים ----------
@app.on_event("startup")
def init_reports():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS reports(
            call_id text PRIMARY KEY, phone text, street text, hour int, cars int,
            recording text, created timestamptz DEFAULT now())""")


def report_call(p):
    phone, call_id = p.get("ApiPhone", ""), re.sub(r"\W", "", p.get("ApiCallId", ""))[:40]
    if not phone.isdigit() or not call_id:
        return bye("לא ניתן לדווח ממספר חסוי")
    with db() as c:
        n = c.execute("SELECT count(*) FROM reports WHERE phone=%s AND created > now() - interval '1 day'",
                      (phone,)).fetchone()[0]
    if n >= 3:
        return bye("ממספר זה כבר נקלטו הדיווחים להיום תודה רבה")
    if "street" not in p:
        return record("יומן שבת\nאמרו את שם הרחוב שבו ראיתם כניסת רכבים ובסיום הקישו סולמית",
                      "street", call_id + "r")
    if "hour" not in p:
        return ask("באיזו שעה בערך\nהקישו שעה בין 0 ל 23 ובסיום סולמית", "hour", "", 2)
    if "cars" not in p:
        return ask("כמה רכבים ראיתם\nהקישו מספר ובסיום סולמית", "cars", "", 2)
    if not (p["hour"].isdigit() and int(p["hour"]) < 24 and p["cars"].isdigit() and int(p["cars"]) > 0):
        return bye("הנתונים אינם תקינים נסו שוב")
    try:
        found = matches(transcribe(p["street"], "רחוב בבני ברק"))
    except Exception as e:
        print("report transcribe failed", type(e).__name__)
        found = []
    with db() as c:
        c.execute("INSERT INTO reports VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                  (call_id, phone, found[0] if found else "לבדיקה ידנית",
                   int(p["hour"]), int(p["cars"]), p["street"]))
    start_backup()
    return bye("הדיווח נקלט תודה רבה")


@app.api_route("/report", methods=["GET", "POST"])
async def report(request: Request):
    request_id = request.scope.get("state", {}).get("diagnostic_request_id", "unknown")
    try:
        p = await _read_ivr_params(request)
    except Exception as exc:
        logger.error("ivr_body_parse_failed id=%s path=/report error_type=%s", request_id, type(exc).__name__)
        return PlainTextResponse("bad request", 400)
    if not valid_yemot_secret(p):
        logger.warning("ivr_auth_rejected id=%s path=/report method=%s", request_id, request.method)
        return PlainTextResponse("forbidden", 403)
    if p.get("hangup") == "yes":
        return PlainTextResponse("ok")
    try:
        answer = await run_in_threadpool(report_call, p)
        logger.info("ivr_handler_completed id=%s path=/report response_chars=%s", request_id, len(answer))
        return PlainTextResponse(answer)
    except Exception as exc:
        logger.error("ivr_handler_failed id=%s path=/report error_type=%s", request_id, type(exc).__name__)
        return PlainTextResponse("temporary server error", 500)


@app.get("/summary")
def summary(key: str = ""):
    if not secrets.compare_digest(key.encode(), ADMIN.encode()):
        return PlainTextResponse("forbidden", 403)
    with db() as c:
        rows = c.execute("SELECT street,hour,count(*),sum(cars) FROM reports "
                         "GROUP BY street,hour ORDER BY sum(cars) DESC").fetchall()
        signed = c.execute("SELECT count(*) FROM signers").fetchone()[0]
    body = "".join(f"<tr><td>{html.escape(s)}<td>{h:02d}:00<td>{n}<td>{t}" for s, h, n, t in rows)
    return HTMLResponse(f"""<!DOCTYPE html><html lang="he" dir="rtl"><meta charset="utf-8">
<title>יומן שבת</title><style>body{{font-family:Arial;margin:30px}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #888;padding:8px}}</style>
<h1>יומן שבת: דיווחי תושבים על כניסת רכבים</h1>
<p>מספר החתימות על העצומה: {signed}</p>
<table><tr><th>רחוב<th>שעה<th>מספר דיווחים<th>סך הרכבים שדווחו{body}</table>
<p>הנתונים הם דיווחי תושבים ולא אומתו. ייתכן שאותו רכב דווח יותר מפעם אחת.</p></html>""")


# ---------- שמירת הנתונים בתוך מערכת ימות המשיח ----------
def backup_to_yemot():
    """כותב את כל החתימות והדיווחים לקבצים בתיקייה Atzuma/data"""
    try:
        fill_names()
        with db() as c:
            signers = c.execute("SELECT phone,first_name,last_name,street,house,hebrew_date "
                                "FROM signers ORDER BY signed_at").fetchall()
            reports = c.execute("SELECT street,hour,cars,created FROM reports ORDER BY created").fetchall()
        files = {
            "signatures.csv": [("טלפון", "שם פרטי", "משפחה", "רחוב", "בית", "תאריך")] + list(signers),
            "reports.csv": [("רחוב", "שעה", "רכבים", "מועד הדיווח")] + list(reports),
        }
        for name, rows in files.items():
            out = io.StringIO()
            w = csv.writer(out)
            for row in rows:
                cells = [str("" if v is None else v) for v in row]
                w.writerow(["'" + v if v.startswith(("=", "+", "-", "@")) else v for v in cells])
            r = httpx.post("https://www.call2all.co.il/ym/api/UploadTextFile", timeout=30,
                           data={"token": YEMOT_TOKEN, "what": f"ivr2:/Atzuma/data/{name}",
                                 "contents": out.getvalue()})
            r.raise_for_status()
            if r.json().get("responseStatus") != "OK":
                print("yemot backup rejected", name, r.json().get("message"))
    except Exception as e:
        print("yemot backup failed", type(e).__name__)


def start_backup():
    threading.Thread(target=backup_to_yemot, daemon=True).start()
