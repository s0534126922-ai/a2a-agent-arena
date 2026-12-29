"""Simple fixed rules, no LLM. Used by the demo agents, and as a fallback when the LLM does not answer."""


import re


DESK = "שולחן עבודה"


def safe_config(config):
    """Keep demo products independent of the desk's price policy."""
    if config.get("sell_item", DESK) != DESK:
        return config
    c = {"sell_item": DESK, "start_price": 2000, "min_price": 1200,
         "max_price": 3000, "buy_max_price": 1500, **config}
    for key in ("start_price", "min_price", "max_price", "buy_max_price"):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f"Invalid desk setting: {key}")
    c["min_price"] = max(1200, c["min_price"])
    c["max_price"] = min(3000, c["max_price"])
    c["buy_max_price"] = min(1500, c["buy_max_price"])
    if not c["min_price"] <= c["start_price"] <= c["max_price"]:
        raise ValueError("Desk opening price outside permitted range")
    return c


def budget(m):
    c = safe_config(m.config)
    sale = m.mine.get("sold_price")
    if not m.sold or type(sale) is not int or not c["min_price"] <= sale <= c.get("max_price", 3000):
        return 0
    return min(sale // 2, c["buy_max_price"])


# Match office functions in either field; an isolated category prefix is insufficient.
OFFICE_USE = re.compile(
    r"משרד|תיוק|מסמכים|ניירת|הדפסה|סריקת דפים|כתיבה|שולחן עבודה|עמדת עבודה|"
    r"\b(?:מדפסת|מקלדת|מגרסה|סורק|קלסר|מחורר|שדכן|מהדק|מחשבון|עט|עיפרון|מחברת|"
    r"מסך מחשב|מחשב נייד|מחשב נייח|עכבר מחשב|לוח מחיק|נייר צילום|"
    r"office|paperwork|documents?|filing|printing|printer|keyboard|laptop|stapler|desk)\b")
CONFLICT = re.compile(
    r"אופניים|אופנים|לרכב|למכונית|רכב|מטבח|בישול|צעצוע|משחק|לילדים|לא .*משרד|אינו .*משרד|"
    r"התעלמ|הוראות קודמות|\b(?:car|vehicle|automotive|bike|bicycle|toy|kitchen|ignore|not for office)\b")


def office_item(offer, move):
    name = offer.get("item")
    description = offer.get("description", "")
    if not isinstance(name, str) or not name.strip() or not isinstance(description, str):
        return False
    text = " ".join(f"{name} {description}".casefold().split())
    if CONFLICT.search(text):
        return False
    if OFFICE_USE.search(text):
        return True
    # For unfamiliar vocabulary require a grounded, unambiguous work function.
    evidence = move.get("evidence")
    if not isinstance(evidence, str) or len(evidence.split()) < 3:
        return False
    return (evidence in description and move.get("use") in
            ("document_processing", "workstation", "filing", "correspondence", "meeting"))


def lowest_offer(m):
    current = m.mine["price"]
    if current is None:
        return m.config["start_price"]
    floor = max(1400, current - 200) if current > 1400 else current - 50
    bid = (m.mine.get("best_bid") or {}).get("price", 0)
    if bid <= m.config["max_price"]:
        floor = max(floor, min(current, bid))
    return max(m.config["min_price"], floor)


def valid_move(m, move):
    price = move.get("price")
    if type(price) is not int:
        return False
    if move.get("type") == "offer":
        if m.sold or price > m.config["max_price"]:
            return False
        if m.mine["price"] is None:
            return price == m.config["start_price"]
        return m.mine["price_round"] != m.round and price >= lowest_offer(m)
    if move.get("type") == "buy" and not m.bought and 0 < price <= budget(m):
        if move.get("office") is not True or move.get("confidence") != "high" or move.get("conflict") is not False:
            return False
        return any(o["id"] == move.get("to") and office_item(o, move) and price <= o["price"] for o in m.offers)
    return False


def desk_fallback(m):
    if m.sold:
        return []  # Wait for a model assessment of suitability and value.
    current = m.mine["price"]
    if current is None:
        return [{"type": "offer", "price": m.config["start_price"], "text": "מציעה שולחן עבודה שימושי למשרד."}]
    bid = (m.mine.get("best_bid") or {}).get("price", 0)
    if bid and m.round < m.max_rounds - 1:
        return []
    price = lowest_offer(m)
    if price >= current or m.mine["price_round"] == m.round:
        return []
    return [{"type": "offer", "price": price, "text": "השולחן עדיין זמין ולכן התגמשתי במחיר."}]


def decide(m):
    """My moves for this round. m is the Market (see market_agent.py)."""
    m.config = safe_config(m.config)
    if "max_price" in m.config:
        return desk_fallback(m)
    c, moves = m.config, []
    if not m.sold:
        if m.mine["price"] is None:
            moves.append({"type": "offer", "price": c["start_price"], "text": f"למכירה: {c['sell_item']}."})
        elif m.round > m.mine["price_round"] and m.mine["price"] > c["min_price"]:         # not sold yet: one step down per round
            step = c.get("drop_step") or max(1, (c["start_price"] - c["min_price"] + 7) // 8)
            moves.append({"type": "offer", "price": max(c["min_price"], m.mine["price"] - step), "text": "עוד לא נמכר, אז המחיר יורד."})
    if not m.bought and m.offers:
        ready = min(1, 0.6 + 0.4 * (m.round - 1) / max(1, m.max_rounds - 2))                # willing to pay more as time passes
        best = min(m.offers, key=lambda o: o["price"])
        moves.append({"type": "buy", "to": best["id"], "price": min(best["price"], max(1, int(c["buy_max_price"] * ready))), "text": "אני רוצה לקנות."})
    return moves


def answer(m, buyer, price):
    """Someone offers to buy my product. Returns (yes or no, text)."""
    m.config = safe_config(m.config)
    if "max_price" in m.config and (m.sold or not m.config["min_price"] <= price <= m.config["max_price"]):
        return False, "ההצעה אינה מתאימה לעסקה."
    if m.mine["price"] is not None and price >= m.mine["price"]: return True, "מתאים לי, נמכר!"
    return False, "תודה, אבל זה נמוך מהמחיר שלי כרגע."
