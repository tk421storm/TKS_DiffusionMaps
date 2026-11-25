# Gravship labels, 2026-11-24

On report v1 (`../2026-11-24_v1/`) the user flagged E10, E9, E3, C26, C24, C15, C5, B17, B11, B1, A24, A9, A6: each
showed most, not all, of one connected ship as ship. Cause: blueprints keep only the top terrain, so substructure
under a player's floor is lost, and parts walled with ordinary walls were not enclosed by gravship hull.

v2 grows each ship over the structure joined to it (all of it when it stands free, else the seed's convex outline and
rooms that touch only the ship). `v1_flagged_cards_before_after.png`: each flagged card, v1 left and v2 right; all 13
now cover the whole ship, and 11 of them move from base/ruins to ship only (the "base" was the unfound ship).
