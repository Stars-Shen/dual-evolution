from concurrent.futures import ThreadPoolExecutor
from common import OUT, guard, inventory, save
from generate import generate, get_plans


def drafts(s, plans):
    with ThreadPoolExecutor(5) as ex:
        rows = list(ex.map(lambda i: generate(s, plans, i), range(len(plans))))
    save(OUT / "drafts.json", rows)
    return rows


if __name__ == "__main__":
    guard()
    s = inventory()
    drafts(s, get_plans(s))
    guard()
