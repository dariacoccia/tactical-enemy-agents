import sys, math, random
from pathlib import Path

_CLASSES_DIR = Path(__file__).resolve().parents[1]
if str(_CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSES_DIR))

from units.Combat import strike_sequence, strike_stats
from battle.Movement import get_tile_safety_score

DIFFICULTY_TEMPERATURES = {
    "easy": 3.0,
    "medium": 1.0,
    "hard": 0.3,
}


# Finds the best valid attack tile against an enemy and estimates net gain
def evaluate_enemy_attack(attacker, enemy, grid, enemies = None):
    min_r, max_r = attacker.act_range
    is_ranged = max_r > 1
    er, ec = enemy.position
    defender_tile = grid[er][ec]
    att_dmg, att_hit, _ = strike_stats(attacker, enemy, defender_tile)

    valid_positions = []
    for r, c in attacker.walkable:
        dist = abs(r - er) + abs(c - ec)
        if min_r <= dist <= max_r:
            valid_positions.append((r, c))

    if not valid_positions:
        valid_positions = [attacker.position]

    neutral_safety = (0, 0)
    best_eval = None

    for pos in valid_positions:
        r, c = pos
        attacker_tile = grid[r][c]
        dist = abs(r - er) + abs(c - ec)

        seq = strike_sequence(attacker, enemy, dist)
        def_dmg = 0
        if "def" in seq:
            def_dmg, def_hit, _ = strike_stats(enemy, attacker, attacker_tile)
            if def_hit == 0:
                def_dmg = 0

        # Deterministic forecast assuming hits with hit > 0 land; stops on first KO
        total_dmg_dealt = 0
        total_dmg_received = 0
        for side in seq:
            if side == "att":
                if att_hit > 0:
                    total_dmg_dealt += att_dmg
                if total_dmg_dealt >= enemy.hp:
                    break
            else:
                total_dmg_received += def_dmg
                if total_dmg_received >= attacker.hp:
                    break

        can_kill = total_dmg_dealt >= enemy.hp

        gain = total_dmg_dealt - total_dmg_received
        min_margin, sum_margin = get_tile_safety_score(pos, enemies, excluded_enemy = enemy)
        safety_score = (min_margin, sum_margin)

        score = (
            can_kill,
            gain,
            safety_score if is_ranged else neutral_safety,      
            dist,                                               
            attacker_tile.terrain.defense,                      
            attacker_tile.terrain.avo,                         
            safety_score if not is_ranged else neutral_safety, 
            pos == attacker.position,                        
        )

        if best_eval is None or score > best_eval["score"]:
            best_eval = {
                "score": score,
                "position": pos,
                "enemy": enemy,
                "damage_dealt": total_dmg_dealt,
                "damage_received": total_dmg_received,
                "gain": gain,
                "min_margin": min_margin,
                "sum_margin": sum_margin,
                "is_safe": min_margin > 0,
                "can_kill": can_kill,
            }

    return best_eval


# Samples an attack target using a temperature-scaled softmax over effective gain
def choose_target_softmax(candidates, difficulty="medium", rng=None):
    if not candidates:
        return None, []

    if rng is None:
        rng = random

    temperature = DIFFICULTY_TEMPERATURES.get(difficulty, DIFFICULTY_TEMPERATURES["medium"])
    t = max(1e-3, float(temperature))

    # Penalize targets whose attack tile lies inside another enemy's threat range
    def effective_gain(c):
        margin = c.get("min_margin", 1)
        if margin > 0:
            return c["gain"]
        return c["gain"] - 5 + margin

    sorted_candidates = sorted(candidates, key=effective_gain, reverse=True)

    effective_gains = [effective_gain(c) for c in sorted_candidates]
    max_g = max(effective_gains)
    exp_weights = [math.exp((g - max_g) / t) for g in effective_gains]
    total_weight = sum(exp_weights)

    percentages = []
    for candidate, w in zip(sorted_candidates, exp_weights):
        pct = round((w / total_weight) * 100.0, 2)
        candidate["percentage"] = pct
        percentages.append(pct)

    chosen = rng.choices(sorted_candidates, weights=percentages, k=1)[0]

    return chosen, sorted_candidates
