"""Attach names from local text evidence and within-video timing."""
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import groupby
from statistics import median

import cv2

from .entities import STOP_WORDS, extract_entities
from .fetch import http_url
from .linking import MIN_CAPTION_OVERLAP
from .spelling import TranscriptVocabulary, compact, phonetic_key, similarity
from .visual import (
    _label, dominant_faces, face_group_entry, keyframes, prominent_faces,
    restore_face_crops, split_by_face_seeds,
)

WORD = r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*"
NAME = re.compile(rf"{WORD}(?:[ \t]+{WORD}){{0,4}}")
CAPTION_FRAME_GAP = 3.1
CAPTION_FRAME_TAIL = 1.5
HONORIFICS = re.compile(
    r"^(associate professor|assoc\.? prof\.?|a/prof\.?|professor|prof\.?|doctor|dr\.?|"
    r"lieutenant colonel|major general|brigadier general|rear admiral|vice admiral|"
    r"colonel|lieutenant|captain|major|brigadier|general|admiral|commander|inspector|superintendent|"
    r"col\.?|ltc\.?|lt\.? col\.?|maj\.?|cpt\.?|bg\.?|gen\.?|adm\.?|insp\.?|supt\.?|"
    r"rev\.?|hon\.?|councillor|judge|mrs\.?|mr\.?|ms\.?|mdm\.?|madam|sir|dame|datuk|dato[’']?|tan sri)(?:\s+|$)", re.I,
)
NAME_SUFFIXES = {suffix.casefold(): suffix for suffix in ("II", "III", "IV", "VI", "Jr.", "Sr.", "PhD", "MD", "DDS", "JD")}
INTRO = re.compile(r"\b(?:i[’']m|i am|my name is|je suis|je m[’']appelle)\s+", re.I)
ADDRESS = re.compile(r"\b(?:thank you|thanks|so)\s*,?\s+", re.I)
PARTICLES = {"de", "del", "du", "la", "le", "van", "von", "der", "den", "bin", "binti"}
NON_NAMES = STOP_WORDS | {"with", "here", "from", "un", "une", "avec", "très", "en", "à",
                         "minister", "president", "mr", "mrs", "ms", "dr", "the"}
ROLE_WORDS = set(
    "group centre center ministry agency conference "
    "department team unit operation operations authority foundation institute university alliance "
    "committee office bureau director manager lead chief officer professor division services college "
    "commander commissioner superintendent "
    "correspondent reporter presenter journalist editor anchor producer contributor "
    "founder specialist researcher analyst lecturer "
    "directora periodista corresponsal redactor redactora presentador presentadora "
    "directeur directrice journaliste rédacteur rédactrice présentateur présentatrice "
    "korrespondent korrespondentin redakteur redakteurin "
    # Public office and profession titles that appear alone on a caption's role line.
    "senator minister president governor ambassador spokesperson spokesman spokeswoman "
    "chairman chairwoman secretary economist scientist politician diplomat adviser advisor "
    "executive councillor councilor lawmaker legislator".split()
)
DEMONYMS = set(
    "afghan african american arab argentine asian australian austrian bangladeshi belgian "
    "brazilian british canadian chinese colombian croatian czech danish dutch egyptian english "
    "european filipino finnish french german greek hungarian indian indonesian iranian iraqi irish "
    "israeli italian japanese kenyan korean lebanese malaysian mexican moroccan nepalese "
    "nigerian norwegian pakistani palestinian peruvian polish portuguese romanian russian saudi "
    "scottish singaporean spanish sudanese swedish swiss syrian taiwanese thai tunisian turkish "
    "ukrainian vietnamese welsh français française marocain marocaine francophone anglophone".split()
)


# Chinese names on captions: usually two to four Han characters with no spaces,
# starting with a family name. Requiring a known family name keeps ordinary
# words and place names out. Transliterated foreign names join their parts with
# a middle dot (约翰·史密斯) and do not need a known family name.
HAN = "\u3400-\u4dbf\u4e00-\u9fff"
HAN_TEXT = re.compile(f"[{HAN}]")
HAN_DOTS = "·•・‧"
HAN_DOTTED = re.compile(f"[{HAN}]{{1,6}}(?:[{HAN_DOTS}][{HAN}]{{1,6}}){{1,2}}")
HAN_SURNAMES = set(
    "王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭何高林罗羅郑鄭梁谢謝宋唐许許韩韓冯馮邓鄧曹彭"
    "曾萧蕭田董袁潘蒋蔣蔡余餘杜叶葉程苏蘇魏吕呂丁任沈姚卢盧姜崔钟鍾谭譚陆陸汪范金石廖贾賈夏韦韋"
    "付方白邹鄒孟熊秦邱江尹薛闫閆段雷侯龙龍史陶黎贺賀顾顧毛郝龚龔邵万萬钱錢严嚴覃武戴莫孔向汤湯"
    "常温溫康施文牛樊葛邢安齐齊易乔喬伍庞龐颜顏倪庄莊聂聶章鲁魯岳翟殷詹申欧歐耿关關兰蘭焦俞左柳"
    "甘祝包宁寧尚符舒阮柯纪紀梅童凌毕畢单單季裴霍涂塗成苗谷盛曲翁冉骆駱蓝藍路游辛靳管柴蒙鲍鮑华華"
    "喻祁蒲房滕屈饶饒解牟艾尤阳陽时時穆农農司卓古吉缪繆简簡车車项項连連芦蘆麦麥褚娄婁窦竇戚岑景党黨"
    "宫宮费費卜冷晏席卫衛米柏宗瞿桂全佟应應臧闵閔苟邬鄔边邊卞姬师師和仇栾欒隋商刁沙荣榮巫寇桑郎甄丛叢"
    "仲虞敖巩鞏明佘池查麻苑迟遲邝鄺官封谈談匡鞠惠荆荊乐樂冀郁胥南班储儲原栗燕楚鄢劳勞谌諶奚皮粟冼蔺藺"
    "楼樓盘盤满滿闻聞位厉厲伊仝区區郜海阚闞花权權强強帅帥屠豆朴盖蓋练練廉禹井祖漆巴丰丰支卿国國狄平计計"
    "索宣晋晉相初门門云雲容敬来來扈晁芮都普阙闕浦戈伏鹿薄邸雍辜羊阿乌烏母裘亓修邰赫杭况況那宿鲜鮮印逯隆茹"
    "诸諸战戰慕危玉银銀亢嵇公哈湛宾賓戎勾茅利於呼居揭干但尉冶斯元束檀衣信展阴陰昝智幸奉植衡富尧堯闫"
)
HAN_COMPOUND_SURNAMES = {
    "欧阳", "歐陽", "司马", "司馬", "诸葛", "諸葛", "上官", "东方", "東方", "皇甫", "尉迟", "尉遲",
    "公孙", "公孫", "慕容", "长孙", "長孫", "夏侯", "轩辕", "軒轅", "令狐", "宇文", "司徒", "端木",
    "澹台", "澹臺", "申屠", "呼延", "西门", "西門",
}
# Words that make a short Han line a title, an organisation or a label, not a name.
HAN_NON_NAME = re.compile(
    "记者|記者|主持|主播|评论|評論|部长|部長|总统|總統|主席|发言人|發言人|教授|博士|先生|女士|小姐|"
    "局长|局長|院长|院長|市长|市長|总理|總理|委员|委員|经理|經理|主任|校长|校長|议员|議員|大使|将军|將軍|"
    "司令|总裁|總裁|董事|代表|专家|專家|学者|學者|医生|醫生|律师|律師|老师|老師|同学|同學|警官|官员|官員|"
    "新闻|新聞|报道|報道|直播|现场|現場|中国|中國|台湾|臺灣|台灣|香港|新加坡|政府|公司|集团|集團|大学|大學"
)


def _han_compact(text):
    """Remove spaces OCR puts between Han characters (王 小 明 -> 王小明)."""
    return re.sub(f"(?<=[{HAN}{HAN_DOTS}])\\s+(?=[{HAN}{HAN_DOTS}])", "", text.strip())


def _han_caption_name(text):
    text = _han_compact(text)
    if HAN_NON_NAME.search(text):
        return False
    if HAN_DOTTED.fullmatch(text):
        return True
    if not re.fullmatch(f"[{HAN}]{{2,4}}", text):
        return False
    if text[:2] in HAN_COMPOUND_SURNAMES:
        return len(text) >= 3
    return text[0] in HAN_SURNAMES


def _without_honorific(name):
    return HONORIFICS.sub("", name, count=1)


def _caption_display(name):
    match = HONORIFICS.match(name)
    body = name[match.end():] if match else name
    parts = body.split()
    words = []
    for index, word in enumerate(parts):
        key = word.casefold()
        if index and key in PARTICLES:
            word = key
        elif index >= 2 and index == len(parts) - 1 and key in NAME_SUFFIXES:
            word = NAME_SUFFIXES[key]
        elif word.isupper() or word.islower():
            word = word.title()
        words.append(word)
    if match:
        title = match[1].title().replace("A/prof", "A/Prof")
        if match[1].casefold().rstrip(".") in {"col", "ltc", "lt col", "maj", "cpt", "bg"}:
            title = match[1].upper()
        words.insert(0, title)
    return " ".join(words)


def _name_key(name):
    name = _without_honorific(name)
    return " ".join(name.casefold().replace("’", "'").split())


def _name_word(word):
    return (word[0].isupper() and word.casefold() not in NON_NAMES
            and word.casefold().split("-")[0] not in DEMONYMS)


def _name_variant(first, second):
    first, second = sorted((_name_key(first), _name_key(second)), key=len)
    return (f" {first} " in f" {second} "
            or SequenceMatcher(None, first, second).ratio() >= 0.8)


def _name_at(text, start, entities):
    prefix = HONORIFICS.match(text[start:])
    title = prefix[0] if prefix else ""
    start += len(title)
    for name in sorted(entities, key=len, reverse=True):
        if text.startswith(name, start) and (
            start + len(name) == len(text) or not text[start + len(name)].isalpha()
        ) and NAME.fullmatch(name) and all(
            _name_word(word) or (index and word in PARTICLES)
            for index, word in enumerate(name.split())
        ):
            return title + name
    match = NAME.match(text, start)
    words = []
    for word in match.group().split() if match else ():
        if _name_word(word):
            words.append(word)
        elif words and word in PARTICLES:
            words.append(word)
        else:
            break
    while words and words[-1].casefold() in PARTICLES:
        words.pop()
    return title + " ".join(words) if words else ""


def _record(name, source, evidence, confidence, *, speaker=None, person=None):
    return {"name": name, "source": source, "evidence": evidence, "confidence": confidence,
            "speaker": speaker, "person": person}


def _transcript_names(transcript, speakers):
    known = {row["speaker"] for row in speakers or []}
    records = []
    for span in transcript:
        sender = span.get("speaker")
        others = known - {sender} if sender in known else set()
        addressee = next(iter(others)) if len(others) == 1 else None
        english = (span.get("english") or "").strip()
        original = span.get("text") or ""
        text = english or original
        if not (INTRO.search(text) or ADDRESS.search(text)):
            continue
        evidence = {"quote": original, "timestamp": span["start"]}
        if english and english != original.strip():
            evidence["translation"] = english
        entities = extract_entities(text)["People-names"]
        for pattern, target, confidence in ((INTRO, sender, 0.95), (ADDRESS, addressee, 0.7)):
            for cue in pattern.finditer(text):
                name = _name_at(text, cue.end(), entities)
                if not name:
                    continue
                tail = text[cue.end() + len(name):].lstrip()
                if cue.group().strip(" ,").casefold() == "so" and not tail.startswith(","):
                    continue
                records.append(_record(_caption_display(name), "transcript", evidence, confidence, speaker=target))
    introductions = defaultdict(set)
    for row in records:
        if row["speaker"] is not None and row["confidence"] == 0.95:
            introductions[row["speaker"]].add(_name_key(row["name"]))
    conflicting = {speaker for speaker, variants in introductions.items()
                   if any(not _name_variant(first, second)
                          for first in variants for second in variants)}
    for row in records:
        speaker = row["speaker"]
        variants = introductions[speaker]
        if speaker in conflicting or (variants and not any(
            _name_variant(row["name"], variant) for variant in variants
        )):
            row["speaker"] = None
    return records


def introduction_pair(transcript):
    early = sorted((span for span in transcript if span["start"] <= 60),
                   key=lambda span: span["start"])
    intros = [row for row in _transcript_names(early, ()) if row["confidence"] == 0.95]
    for index, first in enumerate(intros):
        start = first["evidence"]["timestamp"]
        for second in intros[index + 1:]:
            later = second["evidence"]["timestamp"]
            if later - start >= 2 and not _name_variant(first["name"], second["name"]):
                return start, later
    return None


def distinct_introductions(transcript):
    return introduction_pair(transcript) is not None


def _post_names(source):
    if not http_url(source.get("url") or ""):
        return
    for field in ("title", "description", "uploader"):
        value = source.get("post_title", source.get(field)) if field == "title" else source.get(field)
        text = re.sub(r"[@#][\w.-]+", " ", value or "")
        for candidate in extract_entities(text)["People-names"]:
            name = " ".join(candidate.split())
            if (NAME.fullmatch(name) and len(name.split()) >= 2
                    and all((_name_word(word) and not word.isupper()) or word in PARTICLES
                            for word in name.split())):
                yield _record(_caption_display(name), "post", {"field": field}, 0.5)


def _caption_targets(observations, detections, *, identity_gate=True):
    labels = defaultdict(set)
    for person, rows in detections.items():
        for row in dominant_faces(rows) if identity_gate else rows:
            labels[row.stamp, tuple(row.bbox)].add(person)
    return {
        stamp: [(row.bbox, labels[stamp, tuple(row.bbox)]) for row in prominent_faces(list(frame))]
        for stamp, frame in groupby(sorted(observations, key=lambda row: row.stamp), key=lambda row: row.stamp)
    }


def _caption_face(box, faces, active=None):
    if len(faces) == 1:
        plausible = faces
    else:
        plausible = [(bbox, people) for bbox, people in faces
                     if bbox[0] - bbox[2] <= box[2] and box[0] <= bbox[0] + 2 * bbox[2]]
    if len(plausible) == 1 and len(plausible[0][1]) == 1:
        bbox, labels = plausible[0]
        return next(iter(labels)), tuple(bbox)
    speaking = [bbox for bbox, labels in plausible if labels == {active}]
    if len(speaking) == 1:
        return active, tuple(speaking[0])
    return None, None


def _ocr_engine(*, recovery=False):
    from rapidocr import RapidOCR
    # The detector otherwise enlarges the short side of every wide crop to 736 px.
    return RapidOCR(params={"Global.log_level": "error",
                            "Det.limit_side_len": 736 if recovery else 256,
                            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                            "EngineConfig.onnxruntime.inter_op_num_threads": 2})


def _scan_crop(engine, crop, width, offset, full_resolution):
    height = crop.shape[0]
    if not full_resolution and width > 640:
        crop = cv2.resize(crop, (640, max(1, round(height * 640 / width))),
                          interpolation=cv2.INTER_AREA)
    sx, sy = width / crop.shape[1], height / crop.shape[0]
    result = engine(crop)
    if result.boxes is None or result.txts is None or result.scores is None:
        return []
    seen = set()
    hits = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        text = text.strip()
        if text and text not in seen:
            seen.add(text)
            hits.append({"text": text, "confidence": float(score), "lower_third": True,
                         "frame_size": [width, height + offset],
                         "box": [[float(x) * sx, float(y) * sy + offset] for x, y in box]})
    return hits


def _same_crop(first, second):
    diff = cv2.absdiff(first, second)
    # Local tiles keep a small change in caption lettering from averaging away.
    tiles = diff.reshape(8, 6, 12, 16)
    return diff.mean() < 1.5 and tiles.mean(axis=(1, 3)).max() < 3


CAPTION_SPACING = 2.5


def read_captions(media, detections, *, observations=(), duration=None):
    stamps = sorted({row.stamp for row in observations}
                    | {row.stamp for rows in detections.values() for row in rows})
    # Without face samples (no faces found, or --no-faces), read captions on a
    # fixed schedule so on-screen names are still found.
    scheduled = not stamps
    if scheduled:
        if not duration or not math.isfinite(duration) or duration <= 0:
            return [], "OCR skipped (no sampled visual observations)"
        stamps = [index * CAPTION_SPACING for index in range(math.ceil(duration / CAPTION_SPACING))]
    selected = set()
    last = float("-inf")
    for stamp in stamps:
        if stamp - last >= CAPTION_SPACING:
            selected.add(stamp)
            last = stamp
    hits, cache = [], []
    calls = reused = extra = 0

    def scan(engine, frames, full_size=False):
        nonlocal calls, reused, extra
        for stamp, frame in frames:
            height, width = frame.shape[:2]
            offset = height * 3 // 5
            crop = frame[offset:]
            thumb = cv2.cvtColor(cv2.resize(crop, (192, 48), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
            for signature, size, full, rows in reversed(cache):
                if size == (width, height) and full_size == full and _same_crop(signature, thumb):
                    reused += 1
                    break
            else:
                calls += 1
                extra += int(full_size)
                rows = _scan_crop(engine, crop, width, offset, full_size)
                cache.append((thumb, (width, height), full_size, rows))
                if len(cache) > 32:
                    cache.pop(0)
            hits.extend(dict(row, timestamp=float(stamp)) for row in rows)

    try:
        engine = _ocr_engine()
    except Exception:
        return hits, "OCR unavailable (0 calls)"
    status = "OCR complete"
    try:
        if scheduled:
            scan(engine, keyframes(media, selected=selected, nearest=True))
        else:
            scan(engine, keyframes(media, selected=selected))
        nearby = _recovery_stamps(hits, selected)
        if nearby:
            scan(_ocr_engine(recovery=True), keyframes(media, selected=nearby, nearest=True), full_size=True)
    except Exception:
        status = "OCR incomplete"
    hits.sort(key=lambda hit: hit["timestamp"])
    return hits, f"{status} ({calls} calls, {extra} recovery calls, {reused} cached frames)"


TITLE_WORDS = ROLE_WORDS | {"host", "consultant", "owner", "co-founder", "senior"}
ROLE_HEADS = TITLE_WORDS - {"group", "centre", "center"}
# Conventional broadcast bylines, scoped to a leading label with a colon.
REPORT_CREDIT = re.compile(
    r"^(?:report(?:er|ing)?(?: by)?|berichterstattung|bericht|reportage(?: de)?|"
    r"reportero|reportera|reportaje|por|informa|reportagem|reporterin|laporan|"
    r"รายงาน|记者|記者)\s*:\s*"
    # German bylines read as "Bericht Name" when OCR drops the colon.
    r"|^(?:bericht|berichterstattung)\s+(?=\S)", re.I,
)
CREDIT = re.compile(r"\bcopyright\b|\ball rights reserved\b", re.I)


@lru_cache(maxsize=2048)
def _role_token(word):
    if word in TITLE_WORDS:
        return word
    # Six letters keep single-edit OCR tolerance away from short names and ranks.
    if len(word) >= 6:
        matches = [title for title in ROLE_HEADS if len(title) >= 6 and abs(len(title) - len(word)) <= 1
                   and similarity(word, title) >= 1 - 1 / max(len(word), len(title)) - 1e-9]
        if len(matches) == 1:
            return matches[0]
    return None


def _caption_name(text, *, allow_short=False):
    if HAN_TEXT.search(text):
        return _han_caption_name(text)
    text = _without_honorific(text)
    words = text.split()
    return (2 <= len(words) <= 4 and NAME.fullmatch(text)
            and not any(word in TITLE_WORDS
                        for word in _name_key(text).split())
            and all((0 < index < len(words) - 1 and word.casefold() in PARTICLES)
                    or (_name_word(word) and (sum(char.isalpha() for char in word) >= 3
                        or (allow_short and len(word) == 2 and word.isalpha()))
                        and (word.isupper() or word == word.title()))
                    for index, word in enumerate(words)))


def _credit_frames(frames, duration):
    credits = set()
    previous = None
    for stamp, hits in sorted(frames.items()):
        lines = {hit["text"].strip() for hit in hits}
        # Credit names can be longer than the names accepted in a lower-third.
        names = {_name_key(line) for line in lines if _caption_name(line)
                 or (NAME.fullmatch(line) and len(line.split()) >= 5 and line.isupper())}
        near_end = duration and stamp >= 0.9 * duration
        if any(CREDIT.search(line) for line in lines):
            credits.add(stamp)
        if previous and stamp - previous[0] <= 6 and names and previous[1] and names != previous[1]:
            combined = names | previous[1]
            if len(combined) >= 4 and (near_end or (len(lines) >= 4 and previous[2] >= 4)):
                credits.update((stamp, previous[0]))
        previous = stamp, names, len(lines)
    return credits


def _bounds(hit):
    if not hit.get("box"):
        return None
    xs, ys = zip(*hit["box"])
    return min(xs), min(ys), max(xs), max(ys)


def _ticker_band(frames):
    """Learn a bottom band from edge-reaching headline fragments with horizontal drift."""
    boxes = [(_bounds(hit), hit) for frame in frames.values() for hit in frame if _bounds(hit)]
    if not boxes:
        return None
    sizes = [hit["frame_size"] for _, hit in boxes if hit.get("frame_size")]
    width, height = (sizes[0] if sizes else
                     (max(box[2] for box, _ in boxes), max(box[3] for box, _ in boxes)))
    candidates = defaultdict(list)
    for (left, top, right, bottom), hit in boxes:
        words = re.findall(r"\w+", hit["text"].casefold())
        if (top >= 0.80 * height and len(words) >= 5
                and (right - left >= 0.5 * width or left <= 0.03 * width or right >= 0.97 * width)):
            candidates[hit["timestamp"]].append((left, top, right, bottom, words))
    votes = []
    previous = []
    previous_stamp = float("-inf")
    for stamp in sorted(frames):
        if stamp - previous_stamp > 6:
            previous = []
        previous_stamp = stamp
        current = candidates[stamp]
        for x, y, right, bottom, words in current:
            for old_x, old_y, old_right, old_bottom, old_words in previous:
                line_height = min(bottom - y, old_bottom - old_y)
                if abs(y - old_y) > 0.25 * line_height:
                    continue
                match = SequenceMatcher(None, old_words, words).find_longest_match()
                # The common run moves when a clipped prefix grows/shrinks or the box moves.
                old_step = (old_right - old_x) / len(old_words)
                step = (right - x) / len(words)
                shift = (x + match.b * step) - (old_x + match.a * old_step)
                if match.size >= 4 and (abs(shift) >= 0.5 * line_height or (
                    old_words != words and abs((right - x) - (old_right - old_x)) >= line_height
                )):
                    votes.append((stamp, y, bottom - y))
                    break
        previous = current
    if len({stamp for stamp, _, _ in votes}) < 3:
        return None
    typical_height = median(size for _, _, size in votes)
    top = median(y for _, y, _ in votes)
    if len({stamp for stamp, y, _ in votes if abs(y - top) <= 0.35 * typical_height}) < 3:
        return None
    return top, typical_height


def _in_ticker(hit, band):
    box = _bounds(hit)
    return bool(box and band and box[1] >= band[0] - 0.25 * band[1])


def _persistent_graphics(frames, duration):
    if not duration:
        return set()
    tracks = []
    exact = defaultdict(list)
    for stamp, hits in sorted(frames.items()):
        for hit in hits:
            box = _bounds(hit)
            if not box:
                continue
            key = compact(hit["text"])
            height = box[3] - box[1]

            def same_region(track):
                return max(abs(a - b) for a, b in zip(track[0], box)) <= height / 2

            track = next((track for track in exact[key] if same_region(track)), None)
            if track is None:
                # Allow one OCR edit for a mark of at least five characters.
                track = next((track for track in tracks if min(len(key), len(track[1])) >= 5
                              and abs(len(key) - len(track[1])) <= 1 and same_region(track)
                              and round((1 - similarity(key, track[1])) * max(len(key), len(track[1]))) <= 1),
                             None)
                if track is None:
                    track = (box, key, [])
                    tracks.append(track)
                exact[key].append(track)
            track[2].append((stamp, id(hit)))
    graphics = set()
    for _, _, rows in tracks:
        stamps = sorted({stamp for stamp, _ in rows})
        covered = sum(max(0, min(CAPTION_FRAME_GAP, following - stamp))
                      for stamp, following in zip(stamps, stamps[1:] + [duration]))
        if len(stamps) >= 3 and len(stamps) * 2 > len(frames) and covered > duration / 2:
            graphics.update(hit for _, hit in rows)
    return graphics


def _logo_clusters(frames):
    """Find compact clusters of recurring short marks, such as mic flags."""
    small = defaultdict(list)
    for stamp, frame in frames.items():
        for hit in frame:
            token = hit["text"].strip().strip("?!").casefold()
            box = _bounds(hit)
            if box is None or not token.isalnum() or len(token) > 5 or token in TITLE_WORDS:
                continue
            x, y, right, bottom = box
            if right - x <= 3.5 * (bottom - y):
                small[token].append((stamp, hit, box))

    recurring = defaultdict(list)
    for rows in small.values():
        for stamp, hit, box in rows:
            x, y, _, bottom = box
            height = bottom - y
            if any(0 < abs(stamp - time) <= 6 and max(abs(x - other[0]), abs(y - other[1])) <= height
                   for time, _, other in rows):
                recurring[stamp].append((hit, box))

    logos = set()
    for rows in recurring.values():
        for hit, (x, y, right, bottom) in rows:
            for other, (a, b, c, d) in rows:
                if other is hit:
                    continue
                gap_x = max(a - right, x - c, 0)
                gap_y = max(b - bottom, y - d, 0)
                height = min(bottom - y, d - b)
                if max(gap_x, gap_y) <= 0.6 * height:
                    logos.update((id(hit), id(other)))
    return logos


def _level_caption(hit):
    points = hit.get("box")
    if not points or len(points) != 4:
        return False
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = points
    height = ((y4 - y1) + (y3 - y2)) / 2
    # Allow minor OCR box jitter, reject appreciable tilt or perspective.
    return height > 0 and max(abs(y2 - y1), abs(y3 - y4), abs(x1 - x4),
                              abs(x2 - x3), abs((y4 - y1) - (y3 - y2))) <= height / 3


def _same_caption_band(hit, reference):
    box, anchor = _bounds(hit), _bounds(reference)
    if not box or not anchor:
        return False
    height = max(box[3] - box[1], anchor[3] - anchor[1])
    return (abs(box[1] - anchor[1]) <= height
            or (abs(box[1] - anchor[1]) <= 1.5 * height and abs(box[0] - anchor[0]) <= height / 2))


def _roleless_position(hit, band, name):
    box = _bounds(hit)
    if not box:
        return False
    size = hit.get("frame_size")
    if band:
        in_band = 0.0 <= band[0] - box[1] <= 4 * band[1]
    else:
        in_band = size and box[1] >= 0.7 * size[1]
    off_center = size and abs((box[0] + box[2]) / 2 - size[0] / 2) >= 0.15 * size[0]
    return bool(in_band and (_without_honorific(name).isupper() or off_center))


def _role_suffix(text):
    tokens = text.split()
    for prefix in (1, 2):
        tail = tokens[prefix:]
        if (tail and tail[0][0].isupper()
                and any(word.strip(",").casefold() in TITLE_WORDS for word in tail[:2])):
            yield " ".join(tail)


def _role_line(text, *, marked=False, continuation=False):
    if HONORIFICS.match(text) and _caption_name(text, allow_short=True):
        return False
    if HONORIFICS.fullmatch(text) and text.casefold() not in TITLE_WORDS:
        return False
    words = re.findall(r"\b[\w’'‐-]+", text)
    if not 1 <= len(words) <= 14 or re.search(r"""[^\w\s(),."“”'’/&\[\]–-]""", text):
        return False
    if not any(char.isalpha() for char in text) or text.endswith("."):
        return False
    if re.fullmatch(r"[A-Z0-9]+", text) and not marked:
        return text.casefold() in TITLE_WORDS
    if marked or any(_role_token(word.casefold()) for word in words):
        return True
    if _caption_name(text, allow_short=True):
        return continuation or any("-" in word for word in words)
    # A tightly aligned label can carry a title in an otherwise unsupported language.
    return not text.islower() or len(words) == 1


def _positioned_roles(name_hit, hits, box):
    left, top, right, bottom = box
    height = bottom - top
    roles = []
    last_bottom = bottom
    for hit in sorted(hits, key=lambda hit: (_bounds(hit) or (0, 0))[1]):
        role_box = _bounds(hit)
        if hit is name_hit or role_box is None or not hit.get("lower_third"):
            continue
        x, y, end_x, end_y = role_box
        overlap = min(right, end_x) - max(left, x)
        text = hit["text"].strip()
        explicit = any(_role_token(word.casefold()) for word in re.findall(WORD, text))
        aligned = abs(x - left) <= (height if explicit else height / 2)
        below = (overlap >= 0.5 * min(right - left, end_x - x)
                 and -0.35 * height <= y - last_bottom <= 0.6 * height
                 and y - bottom <= 2.5 * height)
        above = aligned and -0.35 * height <= top - end_y <= 0.6 * height
        marked = text.startswith(("|", "·", "—", "–"))
        beside = (abs(top - y) <= 0.45 * height
                  and (-0.35 * height if marked else 0) <= x - right <= height)
        if ((below and aligned or above or beside) and
                _role_line(text.lstrip("|·—– "), marked=marked, continuation=below and bool(roles))):
            roles.append({**hit, "text": text.lstrip("|·—– "), "role_marked": marked})
            last_bottom = max(last_bottom, end_y)
    return roles


def _caption_variant(first, second):
    first, second = _name_key(first), _name_key(second)
    if first.replace(" ", "") == second.replace(" ", "") or SequenceMatcher(None, first, second).ratio() >= 0.8:
        return True
    left, right = first.split(), second.split()
    return (len(left) == len(right)
            and sum(a != b for a, b in zip(left, right)) == 1
            and all(SequenceMatcher(None, a, b).ratio() >= 0.75 for a, b in zip(left, right)))


def _recovery_stamps(hits, selected, limit=48):
    frames = defaultdict(list)
    for hit in hits:
        frames[hit["timestamp"]].append(hit)
    credits = _credit_frames(frames, 0)
    candidates = []
    for stamp, frame in frames.items():
        if stamp in credits:
            continue
        for hit in frame:
            text = " ".join(hit["text"].split())
            box = _bounds(hit)
            if box and hit.get("lower_third") and _caption_name(text, allow_short=True):
                roles = _positioned_roles(hit, frame, box)
                candidates.append((stamp, text, box, bool(roles), hit.get("confidence", 0)))
    nearby = set()
    attempted = []
    confirmed = [(stamp, text, box) for stamp, text, box, roles, _ in candidates if roles]
    for stamp, text, box, _, _ in sorted(
        candidates, key=lambda row: (not row[3], not row[1].isupper(), -row[4], row[0])
    ):
        height = box[3] - box[1]
        if any(0 < abs(stamp - time) <= 6 and _caption_variant(text, other)
               and abs(box[0] - bounds[0]) <= height and abs(box[1] - bounds[1]) <= height
               for time, other, bounds in confirmed + attempted):
            continue
        attempted.append((stamp, text, box))
        for delta in (1, -1, 2, -2):
            target = round(stamp + delta, 9)
            if target >= 0 and target not in selected:
                nearby.add(target)
            if len(nearby) >= limit:
                return nearby
    return nearby


def _correct_caption_name(name, rows, vocabulary):
    # The transcript vocabulary is English, so it cannot correct a Han-script name.
    if vocabulary is None or any(roles for _, _, roles in rows) or HAN_TEXT.search(name):
        return name, []
    prefix = HONORIFICS.match(name)
    start = prefix.end() if prefix else 0
    stamps = defaultdict(set)
    for hit, _, _ in rows:
        for word in _without_honorific(hit["text"].strip()).casefold().split():
            stamps[word].add(hit["timestamp"])
    words, changes = [], []
    for word in name[start:].split():
        times = stamps[word.casefold()]
        change = (vocabulary.match(word, times, personal=True)
                  if len(times) == 1 and word.casefold() not in TITLE_WORDS else None)
        words.append(change["to"] if change else word)
        if change:
            changes.append(change)
    return name[:start] + " ".join(words), changes


def _role_consensus(hits, vocabulary):
    groups = []
    for hit in sorted(hits, key=lambda hit: hit["timestamp"]):
        text = hit["text"].strip()
        left, top, _, bottom = _bounds(hit)
        for group in groups:
            anchor = group[0]
            x, y, _, end = _bounds(anchor)
            height = max(bottom - top, end - y)
            if abs(left - x) > height or abs(top - y) > 0.5 * height:
                continue
            score = similarity(compact(text), compact(anchor["text"]))
            shares_suffix = text in _role_suffix(anchor["text"]) or anchor["text"] in _role_suffix(text)
            same_numbers = re.findall(r"\d+", text) == re.findall(r"\d+", anchor["text"])
            if shares_suffix or (same_numbers and (
                score >= 0.75 or (score >= 0.55 and phonetic_key(text) == phonetic_key(anchor["text"]))
            )):
                group.append(hit)
                break
        else:
            groups.append([hit])

    roles, changes = {}, []
    raw = list(dict.fromkeys(hit["text"] for hit in hits))
    for group in groups:
        variants = defaultdict(set)
        for hit in group:
            variants[hit["text"]].add(hit["timestamp"])
        text = max(variants, key=lambda text: (len(variants[text]), text))
        for suffix in _role_suffix(text):
            if suffix in variants and len(variants[suffix]) >= len(variants[text]):
                text = suffix
                break
        for variant in variants:
            if variant != text and variant.casefold() != text.casefold():
                changes.append({"from": variant, "to": text, "evidence": "OCR frame consensus"})
        fixes = {}
        for word in re.findall(WORD, text):
            token = _role_token(word.casefold())
            if token and token != word.casefold():
                fixes[word] = token.upper() if word.isupper() else token.title() if word.istitle() else token
        spacing = None
        if vocabulary is not None:
            spacing = vocabulary.restore_spacing(text, variants[text])
            if spacing is None:
                for word in re.findall(WORD, text):
                    if len(word) < 4:
                        continue
                    if fix := vocabulary.restore_spacing(word, variants[text]):
                        fixes[word] = fix["to"]
                        changes.append(fix)
        if spacing:
            changes.append(spacing)
            roles.setdefault(_name_key(spacing["to"]), spacing["to"])
            continue
        if fixes:
            fixed = re.sub(WORD, lambda match: fixes.get(match[0], match[0]), text)
            if any(word.casefold() in TITLE_WORDS for word in fixes.values()):
                changes.append({"from": text, "to": fixed, "evidence": "role vocabulary"})
            roles.setdefault(_name_key(fixed), fixed)
            continue
        change = (vocabulary.match(text, variants[text]) if vocabulary is not None
                  and not any(hit.get("role_marked") for hit in group)
                  and not HONORIFICS.match(text.strip())
                  and not any(word.casefold() in TITLE_WORDS for word in re.findall(WORD, text)) else None)
        if change:
            changes.append(change)
            text = change["to"]
        roles.setdefault(_name_key(text), text)
    return roles, raw, changes


def _caption_voice_owners(evidence, targets, transcript, winners, linked, duration):
    """Corroborate a stable caption with a unique overlapping voice turn."""
    by_name = defaultdict(set)
    for row, _, trusted in evidence:
        if trusted:
            by_name[row["name"]].add(row["evidence"]["timestamp"])
    proposals = defaultdict(lambda: defaultdict(set))
    for name, reads in by_name.items():
        if len(reads) < 2:
            continue
        batches = []
        for stamp in sorted(reads):
            if not batches or stamp - batches[-1][-1] > CAPTION_FRAME_GAP:
                batches.append([])
            batches[-1].append(stamp)
        for stamps in batches:
            if len(stamps) < 2:
                continue
            if any(len(targets.get(stamp, ())) > 1 for stamp in stamps):
                continue
            start, end = stamps[0], min(duration or float("inf"), stamps[-1] + CAPTION_FRAME_TAIL)
            overlap = defaultdict(float)
            onsets = set()
            for span in transcript:
                speaker = span.get("speaker")
                left, right = span["start"], span.get("end", span["start"])
                seconds = min(end, right) - max(start, left)
                if speaker and seconds > 0:
                    overlap[speaker] += seconds
                    if start - CAPTION_FRAME_GAP <= left < end:
                        onsets.add(speaker)
            if len(overlap) != 1:
                continue
            speaker, seconds = next(iter(overlap.items()))
            if seconds < max(MIN_CAPTION_OVERLAP, (end - start) / 2):
                continue
            person = linked.get(speaker)
            sole_face = any(person and faces and faces[0][1] == {person}
                            for stamp in stamps if (faces := targets.get(stamp)))
            if sole_face or speaker in onsets or winners.get(person) == name:
                if person not in winners or winners[person] == name:
                    proposals[name][speaker].update(stamps)
    claims = defaultdict(set)
    for name, voices in proposals.items():
        for speaker in voices:
            claims[speaker].add(name)
    return {(name, stamp): speaker for name, voices in proposals.items() if len(voices) == 1
            for speaker, stamps in voices.items() if len(claims[speaker]) == 1 for stamp in stamps}


def _caption_names(hits, targets, roles, duration=0, vocabulary=None, role_evidence=None,
                   *, anchors=False, transcript=(), links=()):
    frames = defaultdict(list)
    inline_roles = {}
    for hit in hits:
        if prefix := REPORT_CREDIT.match(hit["text"].strip()):
            raw = hit["text"]
            hit = {**hit, "text": raw.strip()[prefix.end():], "raw_text": raw, "credit": "Reporter"}
            inline_roles[id(hit)] = [{**hit, "text": "Reporter", "role_marked": True}]
        fields = re.split(r"\s*[|·｜]\s*", hit["text"], maxsplit=1)
        if (len(fields) == 2 and not HAN_DOTTED.fullmatch(_han_compact(hit["text"]))
                and _caption_name(fields[0], allow_short=True) and _role_line(fields[1], marked=True)):
            hit = {**hit, "text": fields[0], "raw_text": hit["text"]}
            inline_roles[id(hit)] = [{**hit, "text": fields[1], "role_marked": True}]
        frames[hit["timestamp"]].append(hit)
    ticker = _ticker_band(frames)
    logos = _logo_clusters(frames) | _persistent_graphics(frames, duration)
    frames = {stamp: [hit for hit in frame if id(hit) not in logos and not _in_ticker(hit, ticker)
                      and not re.search(r"[@#]\w", hit["text"])]
              for stamp, frame in frames.items()}
    credits = _credit_frames(frames, duration)
    linked = {row["speaker"]: row["person"] for row in links if row["status"] == "linked"}
    active_faces = {}
    if linked:
        for stamp in frames:
            speaking = {span.get("speaker") for span in transcript
                        if span["start"] < stamp + CAPTION_FRAME_TAIL and span.get("end", span["start"]) > stamp}
            if len(speaking) == 1:
                active_faces[stamp] = linked.get(next(iter(speaking)))
    positioned = {
        id(hit): _positioned_roles(hit, frame, _bounds(hit))
        for frame in frames.values() for hit in frame
        if _bounds(hit) and _caption_name(hit["text"].strip(), allow_short=True)
    }
    bands = [hit for frame in frames.values() for hit in frame
             if _level_caption(hit) and (positioned.get(id(hit)) or id(hit) in inline_roles)]
    captions = defaultdict(list)
    for stamp, frame in frames.items():
        role_boxes = {_bounds(role) for hit in frame for role in positioned.get(id(hit), ())}
        for hit in frame:
            if stamp in credits and not hit.get("credit"):
                continue
            if _bounds(hit) in role_boxes and not (HONORIFICS.match(hit["text"]) or id(hit) in inline_roles):
                continue
            name = " ".join(hit["text"].split())
            if HAN_TEXT.search(name):
                name = _han_compact(name)
            if not hit.get("lower_third") or not _caption_name(name, allow_short=True):
                continue
            box = _bounds(hit)
            block_roles = inline_roles.get(id(hit), []) + positioned.get(id(hit), [])
            standalone = _roleless_position(hit, ticker, name)
            if not block_roles and ((not standalone and not _caption_name(name))
                                    or hit.get("confidence", 0.85) < 0.85):
                continue
            person = None
            excluded = {_bounds(role) for role in block_roles}
            # Count tightly stacked unaccounted lines, excluding subtitles
            # separated from the card and lines already parsed as its role.
            column = set()
            nearby = set()
            if box:
                height = box[3] - box[1]
                for other in frame:
                    bounds = _bounds(other)
                    if (other is hit or not bounds or bounds in excluded
                            or min(box[2], bounds[2]) <= max(box[0], bounds[0])):
                        continue
                    if bounds[3] - bounds[1] < height / 2:
                        continue
                    if abs(bounds[1] - box[1]) <= 2.5 * height:
                        nearby.add(other["text"])
                    if (abs(bounds[0] - box[0]) <= height / 2
                            and abs(bounds[1] - box[1]) <= 3.5 * height):
                        column.add(other["text"])
            crowded = len(nearby) >= 3 or len(column) >= 2
            named = vocabulary is not None and vocabulary.named_form(name)
            common = vocabulary is not None and vocabulary.common_phrase(name)
            band_match = any(_same_caption_band(hit, reference) for reference in bands)
            trusted = (box and _level_caption(hit) and hit.get("confidence", 0.85) >= 0.85
                       and not crowded and (not common or block_roles)
                       and (block_roles or named or (standalone and (_without_honorific(name).isupper() or ticker)
                                                    and (band_match or not bands))))
            if trusted and not hit.get("credit"):
                faces = targets.get(stamp, [])
                active = active_faces.get(stamp)
                person, _ = _caption_face(box, faces, active)
                if not person and block_roles and active and any(labels == {active} for _, labels in faces):
                    person = active
            captions[name].append(({**hit, "trusted_caption": bool(trusted)}, person, block_roles))

    def spelling_rank(name):
        rows = captions[name]
        confirmed = [(hit, roles) for hit, _, roles in rows if roles]
        return (len({hit["timestamp"] for hit, _ in confirmed}),
                sum(len(roles) for _, roles in confirmed),
                max((hit.get("confidence", 0) for hit, _ in confirmed), default=0),
                len({hit["timestamp"] for hit, _, _ in rows}), not name.isupper(), len(name.split()), -len(name), name)

    assignments = defaultdict(lambda: defaultdict(set))
    role_votes = defaultdict(set)
    voice_votes = defaultdict(set)
    evidence = []
    while captions:
        seed = max(captions, key=spelling_rank)
        cluster = [name for name in captions if _caption_variant(seed, name)]
        spelling = next((name for name in sorted(cluster, key=spelling_rank, reverse=True)
                         if HONORIFICS.match(name) and _name_key(name) == _name_key(seed)), seed)
        rows = [row for variant in cluster for row in captions.pop(variant)]
        name, changes = _correct_caption_name(spelling, rows, vocabulary)
        name = _caption_display(name)
        times = sorted({hit["timestamp"] for hit, _, _ in rows})
        repeated = len(times) >= 2
        # A recurring title can have the geometry of a name card. Across
        # separate appearances require a consistent owner or textual support.
        roleless_recurrence = (
            any(b - a > 2 * CAPTION_FRAME_GAP for a, b in zip(times, times[1:]))
            and not any(block for _, _, block in rows)
            and not (vocabulary and vocabulary.named_form(name))
            and len({person for _, person, _ in rows}) != 1
        )
        stable = defaultdict(set)
        for hit, person, block_roles in rows:
            if person and not block_roles:
                x, y, _, bottom = _bounds(hit)
                for other, owner, _ in rows:
                    if owner != person:
                        continue
                    left, top, _, _ = _bounds(other)
                    if (0 < abs(hit["timestamp"] - other["timestamp"]) <= 6
                            and max(abs(left - x), abs(top - y)) <= 0.5 * (bottom - y)):
                        stable[person].add(hit["timestamp"])
        for hit, person, block_roles in rows:
            if roleless_recurrence:
                hit["trusted_caption"] = False
                person = None
            if not block_roles and hit["timestamp"] not in stable[person]:
                person = None
            if not (person or repeated or block_roles):
                continue
            stamp = hit["timestamp"]
            if person:
                assignments[person][name].add(stamp)
                if block_roles:
                    role_votes[person, name].add(stamp)
                if active_faces.get(stamp) == person:
                    voice_votes[person, name].add(stamp)
            record = _record(name, "caption", {"text": hit.get("raw_text", hit["text"]), "timestamp": stamp,
                             "box": hit.get("box")}, min(0.9, max(0.0, hit.get("confidence", 0.8))),
                             person=person)
            if hit["trusted_caption"]:
                record["trusted_caption"] = True
            if hit.get("credit"):
                record["evidence"]["credit_role"] = hit["credit"]
            if block_roles:
                record["evidence"]["role_text"] = list(dict.fromkeys(role["text"] for role in block_roles))
            if changes:
                record["spelling"] = changes
            evidence.append((record, block_roles, hit["trusted_caption"]))
    winners = {}
    if not anchors:
        votes = {(person, name): (len(voice_votes[person, name]), len(role_votes[person, name]), len(stamps))
                 for person, names in assignments.items() for name, stamps in names.items()}
        # A failed split leaves one face group. Keep an evidence winner and abstain on ties.
        while votes:
            accepted = [(person, name) for (person, name), support in votes.items()
                        if all(support > other for (face, caption), other in votes.items()
                               if (face == person or caption == name) and (face, caption) != (person, name))]
            if not accepted:
                break
            winners.update(accepted)
            owners = set(winners.values())
            votes = {pair: support for pair, support in votes.items()
                     if pair[0] not in winners and pair[1] not in owners}

    voices = (_caption_voice_owners(evidence, targets, transcript, winners, linked, duration)
              if transcript and not anchors else {})
    role_hits = defaultdict(list)
    for row, block_roles, trusted in evidence:
        person = row["person"]
        if person and (anchors or winners.get(person) == row["name"]):
            if anchors:
                stamp = row["evidence"]["timestamp"]
                _, bbox = _caption_face(_bounds(row["evidence"]), targets[stamp])
                row["anchor"] = (stamp, bbox)
            elif block_roles:
                role_hits[person].extend(block_roles)
        else:
            row["person"] = None
        if trusted and row["person"] is None:
            row["speaker"] = voices.get((row["name"], row["evidence"]["timestamp"]))
        yield row
    for person, reads in role_hits.items():
        chosen, raw, changes = _role_consensus(reads, vocabulary)
        roles[person].update(chosen)
        if changes and role_evidence is not None:
            role_evidence[person] = {"caption_role_ocr": raw, "spelling": changes}


def split_caption_faces(hits, observations, detections, people, duration, faces_dir, *, media=None):
    if not hits or not detections:
        return []
    targets = _caption_targets(observations, detections, identity_gate=False)
    captions = _caption_names(hits, targets, defaultdict(dict), duration, anchors=True)
    anchors = defaultdict(lambda: defaultdict(set))
    for row in captions:
        if row["person"]:
            anchors[row["person"]][row["name"]].add(row["anchor"])
    diagnostics = []
    for person in list(detections):
        names = {name: times for name, times in anchors[person].items() if len(times) >= 2}
        if len(names) < 2:
            continue
        ordered = sorted(names, key=lambda name: (min(names[name]), name))
        seeds = [names[name] for name in ordered]
        times = [{stamp for stamp, _ in rows} for rows in seeds]
        parts, distance = None, None
        if len(set.union(*times)) == sum(map(len, times)):
            parts, distance = split_by_face_seeds(detections[person], seeds)
        diagnostic = {"person": person, "names": ordered, "seed_distance": distance, "parts": []}
        diagnostics.append(diagnostic)
        if parts is None:
            continue
        if media is not None:
            restore_face_crops(media, parts)
        for index, group in enumerate(parts):
            label = person if index == 0 else _label(len(people))
            entry = face_group_entry(label, group, faces_dir)
            if index == 0:
                people[next(i for i, row in enumerate(people) if row["label"] == person)] = entry
            else:
                people.append(entry)
            detections[label] = group
            diagnostic["parts"].append({"person": label, "count": len(group)})
    return diagnostics


def _caption_agrees(caption, intro):
    first, second = _name_key(caption).split(), _name_key(intro).split()
    if min(len(first), len(second)) < 2:
        return False
    ratio = SequenceMatcher(None, " ".join(first), " ".join(second)).ratio()
    return ratio >= 0.8 or (
        ratio >= 0.68 and SequenceMatcher(None, first[0], second[0]).ratio() >= 0.9
    )


def _reconcile_captions(captions, introductions):
    agreed = defaultdict(list)
    for intro in introductions:
        matching = {row["person"] for row in captions if row["person"] is not None
                    and _caption_agrees(row["name"], intro["name"])}
        if intro["person"] in matching:
            matching = {intro["person"]}
        elif intro["person"] is not None:
            continue
        if len(matching) == 1:
            agreed[next(iter(matching))].append(intro)
    for person, matches in agreed.items():
        if any(not _name_variant(first["name"], second["name"]) for first in matches for second in matches):
            continue
        for intro in matches:
            intro.update(person=person, caption_agreement=True, confidence=0.99)


def _self_intro(row):
    return row["source"] == "transcript" and row["confidence"] >= 0.95


def _display_priority(row):
    if row.get("caption_agreement"):
        return 3
    if _self_intro(row):
        return 2
    return int(row["source"] == "caption")


SIGN_OFF = re.compile(
    rf"(?:^|(?<=[.!?])\s+)(?P<name>{NAME.pattern}),\s+"
    rf"(?P<broadcaster>[A-Z][A-Z0-9&.-]{{1,15}}|{WORD}(?: +{WORD}){{0,3}}),\s+"
    rf"[^.!?]+[.!]?\s*$"
)
REPORTS = re.compile(
    rf"(?:^|(?<=[.!?])\s+)(?:(?:{WORD}(?: +{WORD}){{0,3}})[’']s +)?"
    rf"(?P<name>{NAME.pattern}) +reports(?:[.!](?=\s|$)|\s*$)"
)


def _spoken_caption_match(caption, spoken):
    full, heard = _name_key(caption), _name_key(spoken)
    first, last = full.split()[0], full.split()[-1]
    score = similarity(compact(full), compact(heard))
    if _caption_agrees(caption, spoken) or (
        score >= 0.65 and phonetic_key(full) == phonetic_key(heard)
    ):
        return score
    # Whisper sometimes fuses the full name and inserts sounds before the surname.
    if (" " not in heard and len(last) >= 3 and heard.endswith(last)
            and heard.startswith(first[:2]) and score >= 0.7):
        return score
    return 0.0


def _news_roles(transcript, captions):
    identities = sorted({(row["name"], row["person"]) for row in captions if row["person"]})
    if not identities:
        return set(), []
    speech = defaultdict(list)
    for span in transcript:
        if span.get("speaker"):
            speech[span["speaker"]].append((span["start"], span.get("end", span["start"])))
    caption_speakers = defaultdict(lambda: defaultdict(set))
    for row in captions:
        if row["person"]:
            stamp = row["evidence"]["timestamp"]
            active = {speaker for speaker, turns in speech.items()
                      if any(start <= stamp < end for start, end in turns)}
            if len(active) == 1:
                caption_speakers[row["person"]][next(iter(active))].add(stamp)
    cues = []
    for span in transcript:
        speaker = span.get("speaker")
        if not speaker:
            continue
        original = span.get("text_original", span.get("text", ""))
        for pattern, role in ((SIGN_OFF, "Reporter"), (REPORTS, "Presenter")):
            for cue in pattern.finditer(original):
                if role == "Reporter" and not cue["broadcaster"][0].isupper():
                    continue
                spoken = cue["name"]
                ranked = sorted(((_spoken_caption_match(name, spoken), name, person)
                                 for name, person in identities), reverse=True)
                if not ranked or not ranked[0][0] or (len(ranked) > 1
                        and ranked[0][0] - ranked[1][0] < 0.1):
                    continue
                _, name, person = ranked[0]
                if role == "Reporter" and len(caption_speakers[person][speaker]) < 2:
                    continue
                evidence = {"quote": original, "timestamp": span["start"], "caption_name": name}
                cues.append((speaker, role, person, evidence, span, cue.span("name")))
    reporters = {(speaker, person) for speaker, role, person, *_ in cues if role == "Reporter"}
    reporter_pairs = {(speaker, person) for speaker, person in reporters
                      if sum(other == speaker for other, _ in reporters) == 1
                      and sum(other == person for _, other in reporters) == 1}
    signing_speakers = {speaker for speaker, _ in reporters}
    accepted = [cue for cue in cues if (
        (cue[0], cue[2]) in reporter_pairs if cue[1] == "Reporter"
        else cue[0] not in signing_speakers
    )]
    return reporter_pairs, accepted


def _apply_news_roles(brief, cues):
    roles = {}
    edits = defaultdict(list)
    for speaker, role, _, evidence, span, bounds in cues:
        roles.setdefault(speaker, {"inferred_role": role, "role_evidence": evidence})
        edits[id(span)].append((bounds, _without_honorific(evidence["caption_name"])))
    for row in (*(brief["speakers"] or []), *brief["cards"]):
        row.update(roles.get(row["speaker"], {}))
    for span in brief["transcript"]:
        text = original = span.get("text", "")
        for (start, end), name in sorted(edits[id(span)], reverse=True):
            display = _caption_display(name)
            if text[start:end].casefold() != display.casefold():
                text = text[:start] + display + text[end:]
        if text != original:
            span.update(text=text, text_original=original)


NAME_TOKEN = re.compile(WORD)


def _name_replacer(displays, *, use_titles=False):
    names = defaultdict(dict)
    for name in displays:
        body = _without_honorific(name)
        if len(body.split()) >= 2:
            names[body[0].casefold()].setdefault(_name_key(body), name)

    def replace(text):
        tokens = list(NAME_TOKEN.finditer(text))
        edits = []
        index = 0
        while index < len(tokens):
            first = tokens[index]
            options = names.get(first[0][0].casefold(), {})
            if not options:
                index += 1
                continue
            best = []
            for last in range(index, min(index + 5, len(tokens))):
                if last > index and not text[tokens[last - 1].end():tokens[last].start()].isspace():
                    break
                phrase = text[first.start():tokens[last].end()]
                possessive = re.search(r"[’']s$", phrase, re.I)
                tail = possessive[0] if possessive else ""
                if tail:
                    phrase = phrase[:-len(tail)]
                exact = options.get(_name_key(phrase))
                if exact:
                    best.append((True, 1.0, last, exact, tail))
                    continue
                if last == index and not phrase[0].isupper():
                    continue
                for key, display in options.items():
                    expected, heard = key.split(), phrase.casefold().split()
                    if len(heard) == len(expected):
                        if any(similarity(a, b) < 0.65 and phonetic_key(a) != phonetic_key(b)
                               for a, b in zip(expected, heard)):
                            continue
                    elif len(heard) != 1 and phonetic_key(key) != phonetic_key(phrase):
                        continue
                    score = _spoken_caption_match(display, phrase)
                    if score:
                        best.append((False, score, last, display, tail))
            if best:
                exact, score, last, display, tail = max(best)
                competing = max((weight for _, weight, _, other, _ in best if other != display), default=0)
                if exact or score - competing >= 0.1:
                    preceded_by_title = any(HONORIFICS.fullmatch(text[token.start():first.start()])
                                            for token in tokens[max(0, index - 2):index])
                    if not use_titles or preceded_by_title:
                        display = _without_honorific(display)
                    edits.append((first.start(), tokens[last].end(), display + tail))
                    index = last
            index += 1
        for start, end, display in reversed(edits):
            text = text[:start] + display + text[end:]
        return text

    return replace


def display_names(brief):
    return list(dict.fromkeys(
        row["name"] for rows in (brief["people"], brief["speakers"] or [], brief["cards"])
        for row in rows if row.get("name")
    ))


def _correct_text_fields(row, fields, replace, *, refresh=True):
    for field in fields:
        if isinstance(row.get(field), str):
            original = row.get(f"{field}_original", row[field])
            corrected = replace(original if refresh else row[field])
            if corrected != original:
                row[f"{field}_original"] = original
            else:
                row.pop(f"{field}_original", None)
            row[field] = corrected


def correct_summary_names(brief):
    summary = brief["summary"]
    replace = _name_replacer(display_names(brief), use_titles=True)
    _correct_text_fields(summary, ("text", "topic", "about"), replace)
    for point in summary.get("key_points", []):
        _correct_text_fields(point, ("text",), replace)
    for person in summary.get("ai_people", []):
        _correct_text_fields(person, ("summary", "stance"), replace)
        for claim in person.get("key_claims", []):
            _correct_text_fields(claim, ("text",), replace)
    for card in brief["cards"]:
        for point in (*card.get("claims", ()), *card.get("questions", ())):
            _correct_text_fields(point, ("text",), replace)
    for field in ("topic", "about", "entities"):
        if field in summary:
            brief[field] = summary[field]


def caption_link_evidence(hits, observations, detections, transcript, speakers, duration, *, links=()):
    """Extract lower-third intervals and unique self-introduction matches."""
    if not hits:
        return (), (), ()
    captions = list(_caption_names(hits, _caption_targets(observations, detections),
                                  defaultdict(dict), duration, TranscriptVocabulary(transcript),
                                  transcript=transcript if links else (), links=links))
    stamps = defaultdict(set)
    for row in captions:
        if row["person"] is not None:
            stamps[row["person"]].add(row["evidence"]["timestamp"])
    events = []
    for person, times in sorted(stamps.items()):
        start = last = None
        for stamp in sorted(times):
            if last is None or stamp - last > CAPTION_FRAME_GAP:
                if last is not None:
                    events.append((person, start, min(duration, last + CAPTION_FRAME_TAIL)))
                start = stamp
            last = stamp
        events.append((person, start, min(duration, last + CAPTION_FRAME_TAIL)))

    intros = [row for row in _transcript_names(transcript, speakers)
              if row["speaker"] is not None and _self_intro(row)]
    _reconcile_captions(captions, intros)
    matches = {(row["speaker"], row["person"]) for row in intros if row.get("caption_agreement")}
    reporter_matches, _ = _news_roles(transcript, captions)
    return events, matches, reporter_matches


def restore_transcript_text(transcript):
    for span in transcript:
        for field in ("text", "english"):
            if f"{field}_original" in span:
                span[field] = span.pop(f"{field}_original")


def _merge_partial_names(records):
    full = defaultdict(list)
    for row in records:
        key = _name_key(row["name"])
        if len(key.split()) > 1:
            full[key].append(row)
    kept = []
    for row in records:
        key = _name_key(row["name"])
        words = key.split()
        if not words or row["person"] or row["speaker"] or row["source"] == "post":
            kept.append(row)
            continue
        matches = []
        for longer, variants in full.items():
            tokens = longer.split()
            if len(words) >= len(tokens):
                continue
            for start in range(len(tokens) - len(words) + 1):
                pairs = list(zip(words, tokens[start:]))
                if all(left == right or (min(len(left), len(right)) >= 4
                       and left[0] == right[0]
                       and round((1 - similarity(left, right)) * max(len(left), len(right))) == 1)
                       for left, right in pairs):
                    matches.append((sum(left == right for left, right in pairs), longer, variants))
                    break
        matches.sort(key=lambda match: match[0], reverse=True)
        if not matches or (len(matches) > 1 and matches[0][0] == matches[1][0]):
            kept.append(row)
            continue
        best = max(matches[0][2], key=lambda match: (
            bool(match["person"] or match["speaker"]), _display_priority(match), match["confidence"]
        ))
        alias = {"name": row["name"], "source": row["source"], "evidence": row["evidence"]}
        if alias not in best.setdefault("aliases", []):
            best["aliases"].append(alias)
    return kept


def apply_names(brief, observations, detections):
    restore_transcript_text(brief["transcript"])
    for row in (*(brief["speakers"] or []), *brief["cards"]):
        row.pop("inferred_role", None)
        row.pop("role_evidence", None)
        row.pop("caption_role", None)
    records = _transcript_names(brief["transcript"], brief["speakers"])
    links = {link["speaker"]: link["person"] for link in brief["links"] if link["status"] == "linked"}
    for row in records:
        row["person"] = links.get(row["speaker"])
    hits = brief.get("ocr_hits", [])
    roles = defaultdict(dict)
    role_evidence = {}
    if hits:
        introductions = [row for row in records if _self_intro(row)]
        targets = _caption_targets(observations, detections)
        vocabulary = TranscriptVocabulary(brief["transcript"])
        captions = list(_caption_names(hits, targets, roles, brief.get("duration", 0),
                                       vocabulary, role_evidence,
                                       transcript=brief["transcript"], links=brief["links"]))
        _, cues = _news_roles(brief["transcript"], captions)
        if cues:
            _apply_news_roles(brief, cues)
        _reconcile_captions(captions, introductions)
        records.extend(captions)
        for row in (*(brief["speakers"] or []), *brief["cards"]):
            credits = [caption for caption in captions if caption["speaker"] == row["speaker"]
                       and caption["evidence"].get("role_text")]
            if credits:
                caption = max(credits, key=lambda item: item["confidence"])
                evidence = caption["evidence"]
                role = evidence.get("credit_role") or " · ".join(evidence["role_text"])
                row["caption_role"] = [role]
        agreed = {row["person"]: row["name"] for row in introductions if row.get("caption_agreement")}
        replace = _name_replacer(agreed.get(row["person"], row["name"]) for row in captions if row["person"])
        for span in brief["transcript"]:
            _correct_text_fields(span, ("text", "english"), replace, refresh=False)
    records.extend(_post_names(brief["source"]))

    assignments = defaultdict(list)
    grouped = {}
    for row in _merge_partial_names(records):
        evidence = row["evidence"]
        row["status"] = ("mentioned in the post" if row["source"] == "post"
                         else "assigned" if row["speaker"] or row["person"] else "candidate")
        key = (_name_key(row["name"]), row["status"], row["person"], row["speaker"])
        representative = grouped.setdefault(key, row)
        trusted = representative.get("trusted_caption") or row.get("trusted_caption")
        sample = {**evidence, "source": row["source"]}
        if sample not in representative.setdefault("occurrences", []):
            representative["occurrences"].append(sample)
        if representative is not row:
            for alias in row.get("aliases", ()):
                if alias not in representative.setdefault("aliases", []):
                    representative["aliases"].append(alias)
            for change in row.get("spelling", ()):
                if change not in representative.setdefault("spelling", []):
                    representative["spelling"].append(change)
            if _display_priority(row) > _display_priority(representative) or (
                _display_priority(row) == _display_priority(representative)
                and row["confidence"] > representative["confidence"]
            ):
                representative.update({key: value for key, value in row.items() if key != "aliases"})
        if trusted:
            representative["trusted_caption"] = True
    names = list(grouped.values())
    for row in names:
        samples = row["occurrences"]
        timestamps = [sample["timestamp"] for sample in samples if "timestamp" in sample]
        row["count"] = len(samples)
        if timestamps:
            row.update(first_timestamp=min(timestamps), last_timestamp=max(timestamps))
        for field in ("speaker", "person"):
            if row[field] is not None:
                assignments[field, row[field]].append(row)
    brief["names"] = names
    for field, rows, label in (("person", brief["people"], "label"),
                               ("speaker", brief["speakers"] or [], "speaker"),
                               ("speaker", brief["cards"], "speaker")):
        for row in rows:
            row.pop("name", None)
            row.pop("names", None)
            matches = assignments[field, row[label]]
            if field == "person":
                for key in ("caption_role", "caption_role_ocr", "spelling"):
                    row.pop(key, None)
                row.update(role_evidence.get(row[label], {}))
                if row[label] in roles:
                    row["caption_role"] = list(roles[row[label]].values())
            elif row[label] in links:
                matches = matches + [item for item in assignments["person", links[row[label]]]
                                     if _display_priority(item) and item not in matches]
            if matches:
                row["names"] = matches
                best = max(matches, key=lambda item: (
                    _display_priority(item), item["confidence"], "translation" in item["evidence"]
                ))
                if _display_priority(best):
                    row["name"] = best["name"]
    brief["named_on_screen"] = names_on_screen(brief)


# A lower-third name card stays up for a few seconds. Text that stays longer is
# usually a title, a quoted post or a programme graphic rather than a name card.
NAME_CARD_MAX_SECONDS = 15.0
# The last tenth of a video is where closing credits and sponsor cards appear.
CLOSING_SHARE = 0.9


def _longest_showing(stamps):
    longest = 0.0
    start = previous = stamps[0]
    for stamp in stamps[1:]:
        if stamp - previous > CAPTION_FRAME_GAP:
            start = stamp
        previous = stamp
        longest = max(longest, previous - start)
    return longest


def names_on_screen(brief):
    """List people named by a caption card who could not be matched to a face or a voice.

    A name qualifies only when the caption reader trusted it as a name card (a level
    lower-third line, not crowded by other text), it was read in at least two sampled
    frames, it was shown for no more than NAME_CARD_MAX_SECONDS at a time, and it was
    not only in the closing credits. Names already shown for a face or speaker are skipped.
    """
    duration = brief.get("duration") or 0
    shown = [row["name"] for row in (*brief.get("people", []), *brief.get("cards", []))
             if row.get("name")]
    found = []
    for row in sorted(brief.get("names", []), key=lambda row: row.get("first_timestamp", 0)):
        if row["source"] != "caption" or row["status"] != "candidate" or not row.get("trusted_caption"):
            continue
        samples = [sample for sample in row.get("occurrences", [row["evidence"]]) if "timestamp" in sample]
        stamps = sorted({sample["timestamp"] for sample in samples})
        if len(stamps) < 2 or _longest_showing(stamps) > NAME_CARD_MAX_SECONDS:
            continue
        if duration and stamps[0] >= CLOSING_SHARE * duration:
            continue
        if any(_name_variant(row["name"], other) for other in shown):
            continue
        roles = [role for sample in samples for role in sample.get("role_text", [])]
        if not roles:
            roles = [sample["credit_role"] for sample in samples if sample.get("credit_role")]
        found.append({
            "name": row["name"],
            "role": Counter(roles).most_common(1)[0][0] if roles else None,
            "first_seen": stamps[0],
            "frames": len(stamps),
            "caption": samples[0].get("text", row["name"]),
        })
        shown.append(row["name"])
    return found
