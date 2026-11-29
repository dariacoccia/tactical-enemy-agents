# Generates an HTML page visualizing unit search test cases
#
# Run from the project root: python -B tests/visualize_search.py

from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classes"))

from grid.Tile import Tile
from units.Unit import Unit


def make_unit(job, position, unit_id, team):
    action_range = (1, 2) if job == "Mage" else (1, 1)
    unit = Unit(job, position, action_range, 1)
    unit.id = unit_id
    unit.team = team
    return unit


def place(grid, *units):
    for unit in units:
        row, col = unit.position
        grid[row][col].unit_id = unit.id


def tile_html(position, tile, actor, teammates, opponents, reachable, enemies, allies):
    classes = ["tile"]
    if not tile.terrain.walkable:
        classes.append("cliff")
    elif position in reachable:
        classes.append("reachable")

    occupant = next((unit for unit in (actor, *teammates, *opponents)
                     if unit.position == position), None)
    if occupant is actor:
        classes.append("actor" if actor.alive else "dead")
        symbol = "U"
        label = f"Unità selezionata: {actor.job.weapon}"
    elif occupant is not None:
        if not occupant.alive:
            classes.append("dead")
        elif occupant in enemies:
            classes.append("enemy-target")
        elif occupant is actor.closest_enemy:
            classes.append("closest-enemy")
        elif occupant in allies:
            classes.append("ally-target")
        else:
            classes.append("other-unit")
        symbol = "N" if occupant.team == "enemy" else "A"
        label = f"{'Nemico' if occupant.team == 'enemy' else 'Alleato'} #{occupant.id}"
        if not occupant.alive:
            label += " (sconfitto)"
    elif not tile.terrain.walkable:
        symbol = "×"
        label = "Ostacolo"
    else:
        symbol = ""
        label = "Casella libera"

    if position == actor.approach_tile:
        classes.append("approach")
    row, col = position
    entry_cost = (f'<span class="cost">+{tile.terrain.mov_cost}</span>'
                  if tile.terrain.walkable else "")
    return (f'<div class="{" ".join(classes)}" '
            f'title="{escape(label)} — ({row}, {col}); costo in entrata: {tile.terrain.mov_cost}">'
            f'<span class="coord">{row},{col}</span><span class="symbol">{symbol}</span>'
            f'{entry_cost}</div>')


def render_case(title, description, grid, actor, teammates, opponents, expected):
    walkable, enemies, allies = actor.search(
        grid, {"ally": [actor, *teammates], "enemy": opponents}
    )
    passed = (set(walkable) == set(expected[0]) and
              enemies == expected[1] and allies == expected[2] and
              (len(expected) < 4 or actor.approach_tile == expected[3]) and
              (len(expected) < 5 or actor.closest_enemy is expected[4]))
    cells = "".join(
        tile_html((row, col), tile, actor, teammates, opponents,
                  walkable, enemies, allies)
        for row, line in enumerate(grid) for col, tile in enumerate(line)
    )
    coords = ", ".join(str(position) for position in walkable) or "nessuna"
    enemy_ids = ", ".join(str(unit.id) for unit in enemies) or "nessuno"
    ally_ids = ", ".join(str(unit.id) for unit in allies) or "nessuno"
    closest_id = str(actor.closest_enemy.id) if actor.closest_enemy is not None else "nessuno"
    approach = str(actor.approach_tile) if actor.approach_tile is not None else "nessuna"
    status = "PASS" if passed else "FAIL"
    card = f"""
      <section class="card">
        <div class="heading"><h2>{escape(title)}</h2><span class="status {status.lower()}">{status}</span></div>
        <p>{escape(description)}</p>
        <div class="grid" style="--cols:{len(grid[0])}">{cells}</div>
        <div class="results">
          <div><strong>Caselle raggiungibili</strong><span>{escape(coords)}</span></div>
          <div><strong>Nemici in range</strong><span>{escape(enemy_ids)}</span></div>
          <div><strong>Alleati in range</strong><span>{escape(ally_ids)}</span></div>
          <div><strong>Nemico più vicino</strong><span>{escape(closest_id)}</span></div>
          <div><strong>Casella di avvicinamento</strong><span>{escape(approach)}</span></div>
        </div>
      </section>"""
    return card, passed


def main():
    cards = []
    passed = []

    grid = [[Tile("None", None) for _ in range(5)] for _ in range(5)]
    actor = make_unit("Knight", (0, 0), 1, "ally")
    ally = make_unit("Knight", (2, 1), 2, "ally")
    enemy = make_unit("Knight", (0, 3), 100, "enemy")
    place(grid, actor, ally, enemy)
    card, ok = render_case(
        "Movimento e bersagli", "Il cavaliere si muove di 2 caselle e colpisce a distanza 1.",
        grid, actor, [ally], [enemy],
        ({(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)}, [enemy], [ally]),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None) for _ in range(6)]]
    actor = make_unit("Knight", (0, 0), 1, "ally")
    enemy = make_unit("Knight", (0, 5), 100, "enemy")
    place(grid, actor, enemy)
    card, ok = render_case(
        "Avvicinamento corpo a corpo", "Il cavaliere non può attaccare ora: avanza di 2 caselle verso il nemico lungo il percorso minimo.",
        grid, actor, [], [enemy], ({(0, 0), (0, 1), (0, 2)}, [], [], (0, 2), enemy),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None) for _ in range(6)] for _ in range(3)]
    grid[0][1] = Tile("River", None)
    actor = make_unit("Knight", (0, 0), 1, "ally")
    distant_enemy = make_unit("Knight", (0, 4), 100, "enemy")
    near_enemy = make_unit("Knight", (2, 3), 101, "enemy")
    place(grid, actor, distant_enemy, near_enemy)
    card, ok = render_case(
        "Nemico più vicino per costo",
        f"Il fiume costa {grid[0][1].terrain.mov_cost} in entrata. "
        "Il cavaliere raggiunge il nemico 101 lungo il percorso che passa da (1, 1).",
        grid, actor, [], [distant_enemy, near_enemy],
        ({(0, 0), (1, 0), (1, 1), (2, 0)}, [], [], (1, 1), near_enemy),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None), Tile("Forest", None),
             Tile("None", None), Tile("None", None)]]
    actor = make_unit("Mage", (0, 0), 1, "ally")
    ally = make_unit("Knight", (0, 1), 2, "ally")
    enemy = make_unit("Knight", (0, 3), 100, "enemy")
    place(grid, actor, ally, enemy)
    card, ok = render_case(
        "Attraversare un alleato", "Il mago paga 2 per entrare nel bosco occupato dall'alleato e 1 per uscirne. Può fermarsi oltre l'alleato, ma non sopra di lui.",
        grid, actor, [ally], [enemy], ({(0, 0), (0, 2)}, [enemy], [ally]),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None), Tile("Forest", None),
             Tile("None", None), Tile("None", None)]]
    actor = make_unit("Knight", (0, 0), 1, "ally")
    enemy = make_unit("Knight", (0, 3), 100, "enemy")
    place(grid, actor, enemy)
    card, ok = render_case(
        "Costo in entrata", "Il bosco costa 2: il cavaliere può entrarci, ma non proseguire. Il nemico resta fuori range.",
        grid, actor, [], [enemy], ({(0, 0), (0, 1)}, [], []),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("Forest", None), Tile("None", None), Tile("None", None)]]
    actor = make_unit("Knight", (0, 0), 1, "ally")
    place(grid, actor)
    card, ok = render_case(
        "Partenza senza costo", "Partire dal bosco non costa 2; entrare nelle due caselle successive costa 1 + 1.",
        grid, actor, [], [], ({(0, 0), (0, 1), (0, 2)}, [], []),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None), Tile("None", None)],
            [Tile("Forest", None), Tile("None", None)]]
    actor = make_unit("Knight", (0, 0), 1, "ally")
    place(grid, actor)
    card, ok = render_case(
        "Percorso meno costoso", "La casella in basso a destra è raggiungibile passando da destra: costo totale 2.",
        grid, actor, [], [], ({(0, 0), (0, 1), (1, 0), (1, 1)}, [], []),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None) for _ in range(5)]]
    grid[0][1] = Tile("Cliff", None)
    actor = make_unit("Mage", (0, 0), 1, "ally")
    enemy = make_unit("Knight", (0, 2), 100, "enemy")
    place(grid, actor, enemy)
    card, ok = render_case(
        "Ostacolo e attacco a distanza", "La roccia blocca il movimento, ma il mago raggiunge il nemico con raggio 2.",
        grid, actor, [], [enemy], ({(0, 0)}, [enemy], []),
    )
    cards.append(card)
    passed.append(ok)

    grid = [[Tile("None", None) for _ in range(2)]]
    actor = make_unit("Knight", (0, 0), 1, "ally")
    enemy = make_unit("Knight", (0, 1), 100, "enemy")
    place(grid, actor, enemy)
    enemy.hp = 0
    card, ok = render_case(
        "Nemico sconfitto", "Il nemico resta sulla griglia, ma non compare tra i bersagli vivi.",
        grid, actor, [], [enemy], ({(0, 0)}, [], []),
    )
    cards.append(card)
    passed.append(ok)

    actor.hp = 0
    card, ok = render_case(
        "Unità selezionata sconfitta", "Una unità senza HP restituisce tre liste vuote.",
        grid, actor, [], [enemy], (set(), [], []),
    )
    cards.append(card)
    passed.append(ok)

    page = f"""<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Visualizzazione dei test di ricerca</title>
  <style>
    :root {{ font-family: system-ui, sans-serif; color: #182230; background: #f3f5f9; }}
    body {{ max-width: 1050px; margin: 0 auto; padding: 28px 18px 50px; }}
    h1 {{ margin-bottom: 6px; }}
    .intro {{ color: #526175; margin-top: 0; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 10px 18px; margin: 20px 0 26px; }}
    .legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
    .swatch {{ width: 19px; height: 19px; border-radius: 5px; border: 1px solid #8692a0; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 18px; }}
    .card {{ background: white; border: 1px solid #dce2ea; border-radius: 14px; padding: 18px; box-shadow: 0 2px 8px #1822300d; }}
    .heading {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}
    h2 {{ font-size: 1.15rem; margin: 0; }}
    .card p {{ min-height: 2.6em; color: #526175; }}
    .status {{ font-size: .75rem; font-weight: 800; padding: 5px 9px; border-radius: 20px; }}
    .pass {{ background: #d8f5e4; color: #0a6740; }}
    .fail {{ background: #ffe0dc; color: #a62c23; }}
    .grid {{ display: grid; grid-template-columns: repeat(var(--cols), 52px); gap: 4px; margin: 16px 0; overflow-x: auto; }}
    .tile {{ width: 52px; height: 52px; position: relative; border: 1px solid #c6cdd7; border-radius: 6px; background: #f8fafc; display: grid; place-items: center; box-sizing: border-box; }}
    .coord {{ position: absolute; top: 3px; left: 4px; font-size: 9px; color: #465569; }}
    .symbol {{ font-size: 22px; font-weight: 800; }}
    .cost {{ position: absolute; right: 4px; bottom: 3px; font-size: 10px; font-weight: 700; }}
    .reachable {{ background: #bde8f9; border-color: #66b5d9; }}
    .actor {{ background: #ffdf88; border-color: #ca9222; }}
    .enemy-target {{ background: #ffb9ae; border-color: #d65444; }}
    .closest-enemy {{ background: #ffd8b2; border-color: #c9792c; }}
    .ally-target {{ background: #b9ebbf; border-color: #59ae67; }}
    .approach {{ outline: 3px solid #7145ba; outline-offset: -5px; }}
    .cliff {{ background: #4e5766; color: white; }}
    .cliff .coord {{ color: white; }}
    .dead {{ background: #d7dbe1; color: #637083; }}
    .other-unit {{ background: #eee7d5; }}
    .results {{ display: grid; gap: 5px; font-size: .88rem; }}
    .results div {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .results strong {{ min-width: 158px; }}
    .results span {{ overflow-wrap: anywhere; }}
    @media (max-width: 520px) {{ .cards {{ grid-template-columns: 1fr; }} .card {{ padding: 14px; }} }}
  </style>
</head>
<body>
  <h1>Ricerca delle unità</h1>
  <p class="intro">Risultati calcolati dal codice Python. Il numero +N su una casella indica il costo pagato solo quando vi si entra. Scenari corretti: {sum(passed)}/{len(passed)}.</p>
  <div class="legend">
    <span><i class="swatch actor"></i> Unità selezionata</span>
    <span><i class="swatch reachable"></i> Casella raggiungibile</span>
    <span><i class="swatch enemy-target"></i> Nemico in range</span>
    <span><i class="swatch closest-enemy"></i> Nemico da raggiungere</span>
    <span><i class="swatch ally-target"></i> Alleato in range</span>
    <span><i class="swatch approach"></i> Destinazione di avvicinamento</span>
    <span><i class="swatch cliff"></i> Ostacolo</span>
    <span><i class="swatch dead"></i> Unità sconfitta</span>
  </div>
  <main class="cards">{''.join(cards)}</main>
</body>
</html>
"""
    output = Path(__file__).with_name("search_visualization.html")
    output.write_text(page, encoding="utf-8")
    print(f"Visualizzazione creata: {output}")
    print(f"Scenari corretti: {sum(passed)}/{len(passed)}")
    if not all(passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
