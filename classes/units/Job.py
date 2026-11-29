import random


class Base_Stats:
    def __init__(self, max_hp, spd, defense, res, mov):
        self.max_hp = max_hp
        self.spd = spd
        self.defense = defense
        self.res = res
        self.mov = mov


class Fight_Stats:
    def __init__(self, atk, hit, crit, avo, min_range, max_range):
        self.atk = atk
        self.hit = hit
        self.crit = crit
        self.avo = avo
        self.min_range = min_range
        self.max_range = max_range


class Job:
    def __init__(self, base_stats: Base_Stats, fight_stats: Fight_Stats, weapon):
        self.base_stats = base_stats
        self.fight_stats = fight_stats
        self.weapon = weapon


DB_Jobs: dict[str, Job] = {
    "Barbarian": Job(Base_Stats(22, 8, 3, 0, 3),
                     Fight_Stats(19, 74, 1, 12, 1, 1),
                     "Axe"),
    "Knight": Job(Base_Stats(18, 2, 11, 0, 2),
                  Fight_Stats(17, 86, 2, 3, 1, 1),
                  "Spear"),
    "Cavalier": Job(Base_Stats(18, 6, 7, 0, 5),
                    Fight_Stats(14, 97, 2, 9, 1, 1),
                    "Sword"),
    "Mage": Job(Base_Stats(16, 4, 2, 3, 3),
                Fight_Stats(14, 74, 11, 6, 1, 2),
                "Tome"),
    "Priest": Job(Base_Stats(16, 4, 1, 6, 3),
                  Fight_Stats(0, 0, 0, 6, 1, 1),
                  "Staff"),
}


# Samples random jobs while capping Staff users to at most one per team
def random_jobs(num, rng = None):
    if rng is None:
        rng = random
    names = list(DB_Jobs)
    others = [name for name in names if DB_Jobs[name].weapon != "Staff"]
    jobs = [rng.choice(names) for _ in range(num)]
    priest_found = False
    for i, name in enumerate(jobs):
        if DB_Jobs[name].weapon == "Staff":
            if priest_found:
                jobs[i] = others[rng.randrange(len(others))]
            priest_found = True
    return jobs