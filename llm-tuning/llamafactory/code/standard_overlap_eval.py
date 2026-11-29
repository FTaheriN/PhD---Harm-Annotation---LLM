"""Print hard character span-overlap macro F1 for LLM epoch or zero-shot outputs.

Load the original split files with LLMSpanEvaluator. Generate one response per
post, then call evaluate(). Pass match_by_task_id=True to match by task_id
instead of the original split order.
The file is self-contained and uses only Python built-ins.
"""


CATEGORIES = (
    "Content Leakage", "Overloading", "Physical Harm",
    "Reporting", "Reputational Harm", "Surveillance",
)
CATEGORY_NAMES = {name.casefold(): name for name in CATEGORIES}
CATEGORY_NAMES.update({
    "public opinion manipulation": "Reputational Harm",
    "toxic content": "Overloading",
    "toxicity": "Overloading",
    "impersonation": None,
    "lockout and control": None,
})


class _JSONReader:
    """Read JSON records and model replies without an import or eval()."""

    def __init__(self, text):
        self.text = text
        self.pos = 0

    def _peek(self):
        return self.text[self.pos:self.pos + 1]

    def _space(self):
        while self._peek() in (" ", "\t", "\r", "\n"):
            self.pos += 1

    def _take(self, char):
        if self._peek() != char:
            raise ValueError(f"Expected {char!r} at JSON character {self.pos}.")
        self.pos += 1

    def read(self):
        value = self._value()
        self._space()
        if self.pos != len(self.text):
            raise ValueError(f"Extra data at JSON character {self.pos}.")
        return value

    def _value(self):
        self._space()
        char = self._peek()
        if char == '"':
            return self._string()
        if char in ("[", "{"):
            return self._container(char == "{")
        for word, value in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(word, self.pos):
                self.pos += len(word)
                return value
        if char and char in "-0123456789":
            return self._number()
        raise ValueError(f"Invalid JSON value at character {self.pos}.")

    def _container(self, is_object):
        end = "}" if is_object else "]"
        result = {} if is_object else []
        self.pos += 1
        self._space()
        if self._peek() == end:
            self.pos += 1
            return result
        while True:
            if is_object:
                key = self._string()
                self._space()
                self._take(":")
                result[key] = self._value()
            else:
                result.append(self._value())
            self._space()
            if self._peek() == end:
                self.pos += 1
                return result
            self._take(",")
            self._space()

    def _string(self):
        self._take('"')
        parts = []
        escapes = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f',
                   'n': '\n', 'r': '\r', 't': '\t'}
        while self.pos < len(self.text):
            char = self._peek()
            self.pos += 1
            if char == '"':
                return "".join(parts)
            if char == "\\":
                escape = self._peek()
                self.pos += 1
                if escape == "u":
                    code = self._hex()
                    if 0xD800 <= code <= 0xDBFF and self.text.startswith("\\u", self.pos):
                        self.pos += 2
                        low = self._hex()
                        if 0xDC00 <= low <= 0xDFFF:
                            code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
                        else:
                            self.pos -= 6
                    parts.append(chr(code))
                elif escape in escapes:
                    parts.append(escapes[escape])
                else:
                    raise ValueError(f"Invalid JSON string escape at character {self.pos}.")
            elif ord(char) < 32:
                raise ValueError(f"Unescaped control character at JSON character {self.pos}.")
            else:
                parts.append(char)
        raise ValueError("Unterminated JSON string.")

    def _hex(self):
        digits = self.text[self.pos:self.pos + 4]
        if len(digits) != 4 or any(char not in "0123456789abcdefABCDEF" for char in digits):
            raise ValueError(f"Invalid JSON Unicode escape at character {self.pos}.")
        self.pos += 4
        return int(digits, 16)

    def _digits(self):
        start = self.pos
        while self._peek() and self._peek() in "0123456789":
            self.pos += 1
        if self.pos == start:
            raise ValueError(f"Expected JSON digits at character {self.pos}.")

    def _number(self):
        start = self.pos
        if self._peek() == "-":
            self.pos += 1
        if self._peek() == "0":
            self.pos += 1
        else:
            self._digits()
        if self._peek() == ".":
            self.pos += 1
            self._digits()
        if self._peek() in ("e", "E"):
            self.pos += 1
            if self._peek() in ("+", "-"):
                self.pos += 1
            self._digits()
        token = self.text[start:self.pos]
        return float(token) if any(char in token for char in ".eE") else int(token)


def _read_records(source):
    """Load a JSON/JSONL export or accept a batch of already loaded rows."""
    if isinstance(source, str) or hasattr(source, "__fspath__"):
        with open(source, encoding="utf-8-sig") as handle:
            content = handle.read()
        if not content.strip():
            return []
        try:
            rows = _JSONReader(content).read()
        except ValueError:
            rows = []
            for number, line in enumerate(content.split("\n"), 1):
                if not line.strip():
                    continue
                try:
                    rows.append(_JSONReader(line).read())
                except ValueError as error:
                    raise ValueError(f"{source}, line {number}. {error}") from error
        return rows if isinstance(rows, list) else [rows]
    return list(source)


def _records_by_task_id(rows, description):
    """Index records by task ID, accepting both integer and string IDs."""
    by_id = {}
    for index, row in enumerate(rows, 1):
        task_id = row.get("task_id") if isinstance(row, dict) else None
        if type(task_id) not in (int, str) or not str(task_id).strip():
            raise ValueError(f"{description}, row {index} needs a valid top-level task_id.")
        key = str(task_id).strip()
        if key in by_id:
            raise ValueError(f"{description}, row {index} has duplicate task_id {key!r}.")
        by_id[key] = row
    return by_id


def _result_items(response):
    if isinstance(response, str):
        text = response.strip()
        lines = text.splitlines()
        if len(lines) > 2 and lines[0].casefold() in ("```", "```json") and lines[-1] == "```":
            text = "\n".join(lines[1:-1])
        try:
            response = _JSONReader(text).read()
        except ValueError:
            return None
    if isinstance(response, dict) and isinstance(response.get("annotations"), list):
        return response["annotations"]
    return None


def _category_key(name):
    return " ".join(name.split()).casefold()


def _edit_distance_row(needle, source, budget):
    """Get distances from the whole needle to source prefixes within the edit band."""
    outside = budget + 1
    previous = {index: index for index in range(min(len(source), budget) + 1)}
    for i, char in enumerate(needle, 1):
        row = {0: i} if i <= budget else {}
        for j in range(max(1, i - budget), min(len(source), i + budget) + 1):
            row[j] = min(previous.get(j, outside) + 1, row.get(j - 1, outside) + 1,
                         previous.get(j - 1, outside) + (char != source[j - 1]))
        if min(row.values(), default=outside) > budget:
            return {}
        previous = row
    return previous


def _prediction_category(name, max_edits):
    if not isinstance(name, str) or not name.strip():
        return None
    key = _category_key(name)
    if key in CATEGORY_NAMES:
        return CATEGORY_NAMES[key]
    best, closest = max_edits, set()
    for candidate, category in CATEGORY_NAMES.items():
        if abs(len(candidate) - len(key)) > best:
            continue
        edits = _edit_distance_row(key, candidate, best).get(len(candidate), best + 1)
        if edits < best:
            best, closest = edits, set()
        if edits == best:
            closest.add(category)
    return next(iter(closest)) if len(closest) == 1 else None


def _normalized(text, collapse_space):
    """Fold case and optionally collapse whitespace, retaining source boundaries."""
    pieces, boundaries = [], {0: 0}
    size, in_space = 0, False
    for index, char in enumerate(text, 1):
        if collapse_space and char.isspace():
            if in_space:
                boundaries[size] = index
                continue
            piece, in_space = " ", True
        else:
            piece, in_space = char.casefold(), False
        pieces.append(piece)
        size += len(piece)
        boundaries[size] = index
    return "".join(pieces), boundaries


def _unique_range(source, needle, boundaries):
    """Return the original range and whether multiple matches were found."""
    found = None
    start = source.find(needle)
    while start >= 0:
        end = start + len(needle)
        if start in boundaries and end in boundaries:
            if found is not None:
                return None, True
            found = boundaries[start], boundaries[end]
        start = source.find(needle, start + 1)
    return found, False


def _candidate_starts(source, needle, budget, last_start):
    # A match using at most k edits must leave at least one of k+1 disjoint
    # pieces intact. Insertions/deletions can shift its implied start by k.
    if budget >= len(needle):
        return range(last_start + 1)
    starts = set()
    for piece in range(budget + 1):
        left = piece * len(needle) // (budget + 1)
        right = (piece + 1) * len(needle) // (budget + 1)
        seed = needle[left:right]
        hit = source.find(seed)
        while hit >= 0:
            approximate = hit - left
            starts.update(range(max(0, approximate - budget), min(last_start, approximate + budget) + 1))
            hit = source.find(seed, hit + 1)
    return starts


def _fuzzy_range(source, needle, boundaries, cutoff, fixed=False):
    """Find a unique best range strictly above the edit-similarity cutoff."""
    if cutoff is None or cutoff >= 1:
        return None
    minimum = max(1, int(cutoff * len(needle)))
    maximum = int(min(len(source), len(needle) / cutoff))
    if minimum > maximum or (fixed and len(source) != maximum):
        return None
    # Inclusive search bounds may include extra candidates. The strict
    # similarity check below decides acceptance.
    budget = int((1 - cutoff) * max(len(needle), maximum)) + 1
    starts = (0,) if fixed else _candidate_starts(source, needle, budget, len(source) - minimum)
    best_range, best_score, tied = None, cutoff, False
    for start in starts:
        if start not in boundaries:
            continue
        distances = _edit_distance_row(needle, source[start:start + maximum], budget)
        for length, edits in distances.items():
            end = start + length
            if length < minimum or end not in boundaries or (fixed and end != len(source)):
                continue
            score = 1 - edits / max(len(needle), length)
            if score > best_score:
                best_range, best_score, tied = (boundaries[start], boundaries[end]), score, False
            elif best_range is not None and score == best_score:
                tied = True
    return None if tied else best_range


def _locate(text, quote, annotation, cutoff):
    if not isinstance(quote, str) or not quote.strip():
        return None
    fixed = "start" in annotation or "end" in annotation
    if fixed:
        start, end = annotation.get("start"), annotation.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            return None
        source = text[start:end]
        if source.casefold() == quote.casefold():
            return start, end
    else:
        start = text.find(quote)
        if start >= 0:
            return (start, start + len(quote)) if text.find(quote, start + 1) < 0 else None
        source = text
        folded, boundaries = _normalized(source, False)
        found, repeated = _unique_range(folded, quote.casefold(), boundaries)
        if found is not None or repeated:
            return found

    folded, boundaries = _normalized(source, True)
    needle = _normalized(quote, True)[0]
    if fixed and folded == needle:
        return start, end
    if not fixed:
        found, repeated = _unique_range(folded, needle, boundaries)
        if found is not None or repeated:
            return found
    found = _fuzzy_range(folded, needle, boundaries, cutoff, fixed=fixed)
    return (start, end) if fixed and found is not None else found


def _character_ranks(text):
    ranks = [0]
    for char in text:
        ranks.append(ranks[-1] + (not char.isspace()))
    return ranks


def _position_mask(bounds, ranks):
    # One bit per non-whitespace character. Intersections and unions use & and |.
    start, end = (ranks[index] for index in bounds)
    return ((1 << (end - start)) - 1) << start


def _values(raw):
    return [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []


def _gold_post(row, text_column, span_column, category_field, offset_unit):
    text = row[text_column]
    if not isinstance(text, str):
        raise ValueError(f"{text_column!r} must contain original post text.")
    annotations = row[span_column]
    if isinstance(annotations, str):
        annotations = _JSONReader(annotations).read()
    if not isinstance(annotations, list):
        raise ValueError(f"{span_column!r} must contain an annotation list.")

    utf16 = None
    if offset_unit == "utf16":
        utf16, offset = {0: 0}, 0
        for index, char in enumerate(text, 1):
            offset += 2 if ord(char) > 0xFFFF else 1
            utf16[offset] = index

    names_by_bounds = {}
    fields = ("mapped_category", "labels", "categories") if category_field == "auto" else (category_field,)
    for annotation in annotations:
        if not isinstance(annotation, dict):
            raise ValueError("Gold annotations must be objects.")
        if span_column == "results" and ("type" in annotation or "from_name" in annotation):
            if annotation.get("type") != "labels" or annotation.get("from_name") not in ("harm_span", "harm_spans"):
                continue
            if annotation.get("to_name", "content") != "content":
                raise ValueError("Gold harm annotations must target content.")
        item = annotation.get("value", annotation)
        if not isinstance(item, dict):
            raise ValueError("Gold span values must be objects.")
        start, end = item.get("start"), item.get("end")
        if type(start) is not int or type(end) is not int:
            raise ValueError("Gold span offsets must be integers.")
        if utf16 is not None:
            if start not in utf16 or end not in utf16:
                raise ValueError("Gold UTF-16 span does not end on valid character boundaries.")
            start, end = utf16[start], utf16[end]
        if not 0 <= start < end <= len(text):
            raise ValueError(f"Gold span [{start}, {end}) is outside the original text.")
        if item.get("text") is not None and item["text"] != text[start:end]:
            raise ValueError(f"Gold text disagrees with its offsets at [{start}, {end}).")

        selected = next((item[field] for field in fields if item.get(field) is not None), None)
        labels = _values(selected)
        if not labels:
            raise ValueError(f"No gold categories at [{start}, {end}).")
        accepted = names_by_bounds.setdefault((start, end), set())
        for label in labels:
            key = _category_key(label) if isinstance(label, str) else None
            if key not in CATEGORY_NAMES:
                raise ValueError(f"Unknown gold category {label!r}. Check gold_category_field.")
            category = CATEGORY_NAMES[key]
            if category is not None:
                accepted.add(category)

    ranks = _character_ranks(text)
    per_category = {category: [] for category in CATEGORIES}
    for bounds, categories in names_by_bounds.items():
        mask = _position_mask(bounds, ranks)
        if mask:
            for category in categories:
                per_category[category].append((mask, len(categories) == 1))
    return text, ranks, per_category


def _predicted_post(response, text, ranks, cutoff, category_edits):
    """Read parsed or raw output and return category spans and unplaced labels."""
    annotations, from_raw = None, False
    if isinstance(response, dict):
        if not response.get("llm_error") and response.get("valid_format") is not False:
            annotations = _result_items(response)
            if annotations is None:
                annotations = _result_items(response.get("prediction"))
        if annotations is None:
            from_raw = True
            for field in ("raw_output", "raw_prediction"):
                annotations = _result_items(response.get(field))
                if annotations:
                    break
    else:
        annotations = _result_items(response)

    by_bounds = {}
    unplaced = {category: 0 for category in CATEGORIES}
    for item in annotations or ():
        if not isinstance(item, dict):
            continue
        raw = next((item[field] for field in ("token_type", "harm_category", "annotation_type") if field in item), None)
        labels = {_prediction_category(name, category_edits) for name in _values(raw)} - {None}
        if not labels:
            continue
        bounds = _locate(text, item.get("span_text", item.get("text")), item, cutoff)
        if bounds is None:
            for category in labels:
                unplaced[category] += 1
        else:
            by_bounds.setdefault(bounds, set()).update(labels)

    predicted = {category: [] for category in CATEGORIES}
    for bounds, labels in by_bounds.items():
        mask = _position_mask(bounds, ranks)
        if mask:
            for category in labels:
                predicted[category].append(mask)
    if from_raw and not by_bounds:
        # Unrecoverable exporter failure is scored as an empty response.
        unplaced = dict.fromkeys(CATEGORIES, 0)
    return predicted, unplaced


def _union(masks):
    union = 0
    for mask in masks:
        union |= mask
    return union


class LLMSpanEvaluator:
    """Cache the original gold splits and score one prediction batch at a time."""

    def __init__(self, gold_paths, *, text_column="content", span_column="results",
                 gold_category_field="auto", gold_offset_unit="utf16",
                 quote_min_similarity=0.98, category_max_edits=2, match_by_task_id=False):
        if not isinstance(gold_paths, dict) or not gold_paths:
            raise ValueError("gold_paths must map split names to their original JSON or JSONL files.")
        if gold_offset_unit not in ("utf16", "python"):
            raise ValueError("gold_offset_unit must be 'utf16' or 'python'.")
        if quote_min_similarity is not None and (
            type(quote_min_similarity) not in (float, int) or not 0 < quote_min_similarity <= 1
        ):
            raise ValueError("quote_min_similarity must be in (0, 1] or None.")
        if type(category_max_edits) is not int or category_max_edits < 0:
            raise ValueError("category_max_edits must be a nonnegative integer.")
        self.quote_min_similarity = quote_min_similarity
        self.category_max_edits = category_max_edits
        self.match_by_task_id = match_by_task_id
        self._gold_task_ids = {}
        self.gold = {}
        for split, source in gold_paths.items():
            rows = _read_records(source)
            if match_by_task_id:
                by_id = _records_by_task_id(rows, f"Gold split {split!r}")
                self._gold_task_ids[split] = tuple(by_id)
            posts = []
            for index, row in enumerate(rows, 1):
                try:
                    posts.append(_gold_post(row, text_column, span_column, gold_category_field, gold_offset_unit))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Gold split {split!r}, row {index}. {error}") from error
            if not posts:
                raise ValueError(f"Gold split {split!r} is empty.")
            self.gold[split] = posts

    def texts(self, split="validation"):
        """Return the input texts in original split order."""
        return [text for text, _, _ in self.gold[split]]

    def task_ids(self, split="validation"):
        """Return the IDs in the same order as texts() when ID matching is enabled."""
        if not self.match_by_task_id:
            raise ValueError("task_ids() requires match_by_task_id=True.")
        return list(self._gold_task_ids[split])

    def evaluate(self, predictions, *, split="validation", epoch=None, allow_subset=False):
        """Print and return hard standard-overlap macro F1 as a float in [0, 1].

        Pass a JSON/JSONL prediction file or a batch of JSON response strings,
        parsed dicts, or prediction-export records. In ID mode, each result must
        be a dict with a top-level task_id. For a failed reply, pass a record with
        the task_id and prediction=None. In row-order mode, pass None for that row.
        With allow_subset=True, score only the supplied task IDs in ID mode.
        """
        references = self.gold[split]
        outputs = _read_records(predictions)
        if allow_subset and (not self.match_by_task_id or not outputs):
            raise ValueError("Subset scoring requires ID matching and nonempty predictions.")
        if self.match_by_task_id:
            by_id = _records_by_task_id(outputs, f"Predictions for split {split!r}")
            gold_ids = self._gold_task_ids[split]
            gold_id_set = set(gold_ids)
            missing = gold_id_set - by_id.keys()
            unexpected = by_id.keys() - gold_id_set
            if unexpected or (missing and not allow_subset):
                raise ValueError(
                    f"Predictions for split {split!r} have {len(missing)} missing task IDs "
                    f"(examples: {sorted(missing)[:5]}) and {len(unexpected)} unexpected task IDs "
                    f"(examples: {sorted(unexpected)[:5]})."
                )
            if allow_subset:
                references = [post for task_id, post in zip(gold_ids, references) if task_id in by_id]
            outputs = [by_id[task_id] for task_id in gold_ids if task_id in by_id]
        elif len(outputs) != len(references):
            raise ValueError(f"{split!r} requires one prediction per original gold row. "
                             f"Got {len(outputs)} predictions for {len(references)} rows.")

        precision_credit = dict.fromkeys(CATEGORIES, 0.0)
        recall_credit = dict.fromkeys(CATEGORIES, 0.0)
        predicted_count = dict.fromkeys(CATEGORIES, 0)
        gold_count = dict.fromkeys(CATEGORIES, 0)
        for (text, ranks, categories), response in zip(references, outputs):
            predicted, unplaced = _predicted_post(
                response, text, ranks, self.quote_min_similarity, self.category_max_edits,
            )
            for category in CATEGORIES:
                guesses, targets = predicted[category], categories[category]
                union_gold = _union(mask for mask, _ in targets)
                union_predicted = _union(guesses)
                predicted_count[category] += len(guesses) + unplaced[category]
                precision_credit[category] += sum(
                    (mask & union_gold).bit_count() / mask.bit_count() for mask in guesses
                )
                for mask, required in targets:
                    overlap = (mask & union_predicted).bit_count()
                    # An optional alternative enters per-category recall when
                    # a same-category prediction covers some of its positions.
                    if required or overlap:
                        gold_count[category] += 1
                        recall_credit[category] += overlap / mask.bit_count()

        f1_total = 0.0
        for category in CATEGORIES:
            p = precision_credit[category] / predicted_count[category] if predicted_count[category] else 0.0
            r = recall_credit[category] / gold_count[category] if gold_count[category] else 0.0
            f1_total += 2 * p * r / (p + r) if p + r else 0.0
        macro_f1 = f1_total / len(CATEGORIES)
        stage = "Zero-shot" if epoch is None else f"Epoch {epoch}"
        print(f"{stage} | {split} | hard standard-overlap macro F1: {macro_f1:.6f}", flush=True)
        return macro_f1
