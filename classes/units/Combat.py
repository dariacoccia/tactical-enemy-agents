import random

DOUBLE_SPD_GAP = 5
CRIT_MULTIPLIER = 3
STAFF_HEAL_BASE = 10
PRIEST_MAG = 3
MAGIC_WEAPON = "Tome"
SUPPORT_WEAPON = "Staff"

WEAPON_ADVANTAGE = {
    "Sword": "Axe",
    "Axe": "Spear",
    "Spear": "Sword"
}


def can_attack(job):
    target_job = getattr(job, "job", job)
    if target_job.fight_stats.atk > 0:
        return True
    return False


def can_heal(unit):
    weapon = getattr(unit, "weapon", None)
    if weapon is None and hasattr(unit, "job"):
        weapon = unit.job.weapon
    if weapon == SUPPORT_WEAPON:
        return True
    return False


def role(job):
    if can_heal(job):
        return "support"
    return "ranged" if job.fight_stats.max_range > 1 else "melee"


def heal_amount(unit):
    mag = getattr(unit.job.base_stats, "mag", PRIEST_MAG)
    return mag // 2 + STAFF_HEAL_BASE


def can_counter(defender, dist):
    low, high = defender.job.fight_stats.min_range, defender.job.fight_stats.max_range
    return can_attack(defender.job) and low <= dist <= high


# Returns (atk_bonus, hit_bonus) according to the Weapon Triangle
def get_weapon_triangle_bonuses(attacker_weapon, defender_weapon):
    if not attacker_weapon or not defender_weapon:
        return 0, 0
    if WEAPON_ADVANTAGE.get(attacker_weapon) == defender_weapon:
        return 1, 10
    if WEAPON_ADVANTAGE.get(defender_weapon) == attacker_weapon:
        return -1, -10
    return 0, 0


# Computes (damage, hit, crit) for a single strike
def strike_stats(attacker, defender, defender_tile):
    terrain = defender_tile.terrain
    attack = attacker.job.fight_stats
    target_base = defender.job.base_stats
    
    attacker_weapon = getattr(attacker.job, "weapon", None)
    defender_weapon = getattr(defender.job, "weapon", None)
    
    defense = target_base.res if attacker_weapon == MAGIC_WEAPON else target_base.defense

    atk_bonus, hit_bonus = get_weapon_triangle_bonuses(attacker_weapon, defender_weapon)

    damage = max(0, (attack.atk + atk_bonus) - (defense + terrain.defense))
    hit = min(100, max(0, (attack.hit + hit_bonus) - (defender.job.fight_stats.avo + terrain.avo)))
    crit = min(100, max(0, attack.crit))

    return damage, hit, crit


# Determines the strike order ('att' / 'def') including counter and follow-up strikes
def strike_sequence(attacker, defender, dist):
    counter = can_counter(defender, dist)
    sequence = ["att"]
    if counter:
        sequence.append("def")
    spd_gap = attacker.job.base_stats.spd - defender.job.base_stats.spd
    if spd_gap >= DOUBLE_SPD_GAP:
        sequence.append("att")
    elif -spd_gap >= DOUBLE_SPD_GAP and counter:
        sequence.append("def")
    return sequence


# Resolves combat using 2RN hit/crit rolls and returns (dealt_by_att, dealt_by_def)
def resolve_combat(dist, attacker, defender, attacker_tile, defender_tile, rng=None):
    if rng is None:
        rng = random

    sides = {
        "att": (attacker, defender, defender_tile),
        "def": (defender, attacker, attacker_tile),
    }
    dealt = {"att": 0, "def": 0}
    for side in strike_sequence(attacker, defender, dist):
        striker, target, target_tile = sides[side]
        damage, hit, crit = strike_stats(striker, target, target_tile)

        # 2RN triangular probability roll (average of two uniform draws)
        if (rng.randrange(0, 100) + rng.randrange(0, 100)) / 2 >= hit:
            continue
        if (rng.randrange(0, 100) + rng.randrange(0, 100)) / 2 < crit:
            damage *= CRIT_MULTIPLIER

        damage = min(damage, target.hp)
        target.hp -= damage
        dealt[side] += damage

        if not target.alive:
            if getattr(target_tile, "unit_id", None) == getattr(target, "id", None):
                target_tile.unit_id = None
            break

    if not attacker.alive and getattr(attacker_tile, "unit_id", None) == getattr(attacker, "id", None):
        attacker_tile.unit_id = None
    if not defender.alive and getattr(defender_tile, "unit_id", None) == getattr(defender, "id", None):
        defender_tile.unit_id = None

    return dealt["att"], dealt["def"]