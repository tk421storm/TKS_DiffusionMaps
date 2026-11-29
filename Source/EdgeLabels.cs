using System;
using System.Collections.Generic;
using System.Linq;
using RimWorld;
using UnityEngine;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// The edge input (v5 models) read from the map: per quarter of each side of the square, what lies beyond it.
    /// Follows tools/windows.py exposed_sides for a whole base (the game builds one in an empty square):
    /// - base: built things (edifices, floors; not the edge display's walls) on at least BaseShare of the strip beyond. Training never saw base beside a
    ///   whole base (a whole base has nothing beyond), so this is the game's own rule: buildings there are someone's base;
    /// - blocked: natural rock or ground no wall can stand on (water, marsh, mud, marshy soil: no Heavy affordance) on at
    ///   least half of the quarter's band inside the square plus the strip beyond (off the map the nearest map cell is
    ///   carried on, as "stretch_rock" in training). Training only had rock here (blueprints keep no water); unbuildable
    ///   ground is the game's own reading of "nothing gets built out there";
    /// - exposed otherwise (open ground: the player's side). Unknown is never read from the map.
    /// Labels are side * 4 + quarter: sides N, E, S, W (N = max z); N and S quarters west to east, E and W south to north.
    /// </summary>
    public static class EdgeLabels
    {
        /// <summary>configs/v5.json "exposure": cells looked at beyond the edge, and inside it for rock.</summary>
        public const int Strip = 32, Band = 16;
        public const float BlockedShare = 0.5f;
        /// <summary>Built cells in the strip beyond for "base" (game rule, see above).</summary>
        public const float BaseShare = 0.1f;

        public class Reading
        {
            public readonly int[] labels = new int[16];
            public readonly float[] rock = new float[16], wet = new float[16], built = new float[16];

            public override string ToString()
            {
                var parts = new List<string>();
                string[] sides = { "N", "E", "S", "W" };
                for (int s = 0; s < 4; s++)
                    parts.Add(sides[s] + " " + string.Join(" ", Enumerable.Range(0, 4).Select(q =>
                        $"{LayoutModel.EdgeLabelNames[labels[s * 4 + q]]}(rock {rock[s * 4 + q]:0.00}, unbuildable {wet[s * 4 + q]:0.00}, built {built[s * 4 + q]:0.00})")));
                return string.Join("; ", parts);
            }
        }

        /// <param name="rect">the square (w x w, inside the map)</param>
        public static Reading FromMap(Map map, CellRect rect, int w)
        {
            var r = new Reading();
            CellRect whole = CellRect.WholeMap(map);
            for (int side = 0; side < 4; side++)
                for (int q = 0; q < 4; q++)
                {
                    int a0 = q * w / 4, a1 = (q + 1) * w / 4;
                    int rockCells = 0, wetCells = 0, total = 0, built = 0, inMap = 0;
                    for (int a = a0; a < a1; a++)
                        for (int d = -Band; d < Strip; d++)     // d < 0: inside the square, d >= 0: beyond
                        {
                            IntVec3 c = Cell(rect, w, side, a, d);
                            bool beyond = d >= 0;
                            bool inBounds = c.InBounds(map);
                            // rock: stretched off the map (the nearest map cell); built: map cells beyond only
                            IntVec3 rc = inBounds ? c : whole.ClosestCellTo(c);
                            total++;
                            if (LayoutPlacer.IsNaturalRock(rc, map))
                                rockCells++;
                            else if (Unbuildable(rc, map))
                                wetCells++;
                            if (beyond && inBounds)
                            {
                                inMap++;
                                if (IsBuilt(c, map))
                                    built++;
                            }
                        }
                    int i = side * 4 + q;
                    r.rock[i] = (float)rockCells / Math.Max(total, 1);
                    r.wet[i] = (float)wetCells / Math.Max(total, 1);
                    r.built[i] = (float)built / Math.Max(inMap, 1);
                    r.labels[i] = r.built[i] >= BaseShare ? LayoutModel.EdgeBase
                        : r.rock[i] + r.wet[i] >= BlockedShare ? LayoutModel.EdgeBlocked
                        : LayoutModel.EdgeExposed;
                }
            return r;
        }

        /// <summary>Map cell `along` cells along side `side` (N and S west to east, E and W south to north) and `d` cells
        /// out from its edge line (d = 0 is the first cell beyond the square, d = -1 the square's own edge cell).</summary>
        static IntVec3 Cell(CellRect rect, int w, int side, int along, int d)
        {
            switch (side)
            {
                case 0: return new IntVec3(rect.minX + along, 0, rect.minZ + w + d);
                case 1: return new IntVec3(rect.minX + w + d, 0, rect.minZ + along);
                case 2: return new IntVec3(rect.minX + along, 0, rect.minZ - 1 - d);
                default: return new IntVec3(rect.minX - 1 - d, 0, rect.minZ + along);
            }
        }

        /// <summary>Ground no wall can stand on (water, marsh, mud, marshy soil), unless something is built over it.</summary>
        static bool Unbuildable(IntVec3 c, Map map)
        {
            TerrainDef t = c.GetTerrain(map);
            return !t.affordances.Contains(TerrainAffordanceDefOf.Heavy) && !t.IsFloor;
        }

        static bool IsBuilt(IntVec3 c, Map map)
        {
            Building ed = c.GetEdifice(map);
            if (ed != null && !(ed.def.building != null && ed.def.building.isNaturalRock) && !EdgeDisplay.IsDisplayWall(ed))
                return true;
            return c.GetTerrain(map).IsFloor;
        }
    }

    /// <summary>
    /// Mod setting "display edge values": a ring of walls 3 cells outside the generated square, each painted the colour of
    /// the edge label the model was given for that stretch (the nearest quarter of the nearest side). The quarters are
    /// split by a one-cell gap. Whatever is on the ring is removed first (rock, plants, buildings, a previous ring); water
    /// and other ground walls can't stand on becomes soil. The ring is unfogged, so it shows inside mountains too.
    /// </summary>
    public static class EdgeDisplay
    {
        public const int Distance = 3;
        /// <summary>base blue, exposed green, unknown white, blocked red (closest structure paint).</summary>
        static readonly Color[] Targets =
        {
            new Color(0.2f, 0.35f, 0.85f), new Color(0.2f, 0.7f, 0.25f), new Color(0.9f, 0.9f, 0.9f), new Color(0.75f, 0.15f, 0.15f),
        };

        static readonly HashSet<int> walls = new HashSet<int>();

        public static bool IsDisplayWall(Thing t) => walls.Contains(t.thingIDNumber);

        /// <summary>The paint used per label, for the log and the legend.</summary>
        public static ColorDef Paint(int label)
        {
            Color target = Targets[label];
            ColorDef best = null;
            float bestDist = float.MaxValue;
            foreach (ColorDef def in DefDatabase<ColorDef>.AllDefsListForReading)
            {
                if (def.colorType != ColorType.Structure)
                    continue;
                Color c = def.color;
                float dist = (c.r - target.r) * (c.r - target.r) + (c.g - target.g) * (c.g - target.g) + (c.b - target.b) * (c.b - target.b);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    best = def;
                }
            }
            return best;
        }

        public static string Legend() => string.Join(", ", Enumerable.Range(0, 4).Select(l => $"{LayoutModel.EdgeLabelNames[l]} = {Paint(l)?.defName ?? "unpainted"}"));

        /// <param name="labels">16 labels, side * 4 + quarter; null draws nothing</param>
        public static void Draw(Map map, CellRect rect, int w, int[] labels)
        {
            if (labels == null)
                return;
            ThingDef stuff = ThingDefOf.Steel;
            CellRect ring = rect.ExpandedBy(Distance);
            foreach (IntVec3 c in ring.EdgeCells)
            {
                if (!c.InBounds(map))
                    continue;
                int label = labels[Slot(rect, w, c, out bool gap)];
                foreach (Thing t in c.GetThingList(map).ToList())
                    if (!(t is Pawn) && t.def.destroyable && !t.Destroyed)
                        t.Destroy();
                map.fogGrid.Unfog(c);
                if (gap)
                    continue;
                if (!c.GetTerrain(map).affordances.Contains(TerrainAffordanceDefOf.Heavy))
                    map.terrainGrid.SetTerrain(c, TerrainDefOf.Soil);
                Thing wall = ThingMaker.MakeThing(ThingDefOf.Wall, stuff);
                GenSpawn.Spawn(wall, c, map);
                walls.Add(wall.thingIDNumber);
                ColorDef paint = Paint(label);
                if (paint != null && wall is Building b)
                    b.ChangePaint(paint);
            }
        }

        /// <summary>Slot (side * 4 + quarter) of a ring cell: the side it is beyond (corners: N or S, as edge_index's
        /// ties), the quarter from its position along that side, clamped to the square.</summary>
        /// gap: the first cell of quarters 1-3 (left empty to mark where a quarter starts).
        static int Slot(CellRect rect, int w, IntVec3 c, out bool gap)
        {
            int side = c.z > rect.maxZ ? 0 : c.z < rect.minZ ? 2 : c.x > rect.maxX ? 1 : 3;
            int along = side == 0 || side == 2 ? c.x - rect.minX : c.z - rect.minZ;
            gap = along > 0 && along < w && along % (w / 4) == 0;
            along = Math.Max(0, Math.Min(w - 1, along));
            return side * 4 + along * 4 / w;
        }
    }
}
