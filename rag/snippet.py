import re
import unicodedata

HAN = r"[\u3400-\u9fff]+"


def fold(text):
    return unicodedata.normalize("NFKC", text).casefold()


def extract_snippet(query, content, max_chars=400):
    if max_chars <= 0:
        return ""
    if len(content) <= max_chars:
        return content
    terms = set()
    for word in re.findall(HAN + r"|[a-z0-9_]+", fold(query)):
        if re.fullmatch(HAN, word) and len(word) > 1:
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
        else:
            terms.add(word)

    ranked = []
    for sentence in re.finditer(r"[^。！？.!?\n]+[。！？.!?\n]*", content):
        text = fold(sentence[0])
        matches = [text.find(term) for term in terms]
        positions = [pos for pos in matches if pos >= 0]
        if positions:
            ranked.append((-len(positions), sentence.start(), sentence.end(), min(positions)))
    if not ranked:
        head = (max_chars - 1) // 2
        return content[:head] + "…" + content[len(content) - (max_chars - head - 1):]

    # Include neighboring characters. Reserve a separator for disjoint windows.
    windows = []
    remaining = max_chars
    for _, start, end, offset in sorted(ranked):
        if remaining <= 0:
            break
        if any(left <= start < right for left, right in windows):
            continue
        if end - start > remaining:
            # Convert the normalized match offset back to the original text.
            low, high = start, end
            while low < high:
                mid = (low + high) // 2
                if len(fold(content[start:mid + 1])) <= offset:
                    low = mid + 1
                else:
                    high = mid
            left = min(max(start, low - remaining // 3), end - remaining)
            right = left + remaining
        else:
            padding = min(32, (remaining - (end - start)) // 2)
            left, right = max(0, start - padding), min(len(content), end + padding)
        windows.append((left, right))
        remaining -= right - left + 1
    merged = []
    for left, right in sorted(windows):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return "…".join(content[left:right] for left, right in merged)
