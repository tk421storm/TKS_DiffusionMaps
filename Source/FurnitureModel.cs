using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;

namespace DiffusionMaps
{
    /// <summary>
    /// The v5 furniture model (docs/PLAN_v5.md): one room at a time. The room sits in a window (32x32) centred on its
    /// bounding box, as in tools/furniture_set.py; the condition grid says per cell 0 room, 1 wall or rock, 2 door,
    /// 3 anything else, and the room type is the density input. The model fills the room cells with tokens: empty, an
    /// anchor (a piece of a class at its position cell, with a rotation) or a covered cell (another cell of a multi-cell
    /// piece of that class). Which def stands for a class is up to the game side (RoomFurnisher, class_defs.json).
    /// No game dependencies.
    /// </summary>
    public class FurnitureModel : IDisposable
    {
        public const int CondRoom = 0, CondWall = 1, CondDoor = 2, CondOther = 3;

        public readonly LayoutModel net;
        /// <summary>Per class: defs the game may use, with their share of the class's pieces in real rooms.</summary>
        public readonly Dictionary<string, ClassDef[]> classDefs;
        readonly int[] tokenClass, tokenRot;
        readonly byte[] tokenKind;   // 0 empty, 1 anchor, 2 covered

        [DataContract]
        public class ClassDef
        {
            [DataMember(Name = "def")] public string def;
            [DataMember(Name = "share")] public float share;
            /// <summary>Share of the def's pieces per room type (its most common types), and per other type.</summary>
            [DataMember(Name = "rooms")] public Dictionary<string, float> rooms;
            [DataMember(Name = "other")] public float other;

            /// <summary>How often this def stands in rooms of the type, relative to the other defs of its class.</summary>
            public float WeightIn(string roomType)
            {
                if (rooms == null)
                    return share;
                float inType = rooms.TryGetValue(roomType, out float s) ? s : other;
                return share * inType;
            }
        }

        public class Piece
        {
            /// <summary>Class index (meta.classes), rotation 0..3, the anchor's window cell.</summary>
            public int cls, rot, anchor;
            /// <summary>Window cells the model gave this piece: the anchor and the covered cells of its class joined to it.</summary>
            public List<int> cells;
            public string ClassName;
        }

        public FurnitureModel(string dir, int threads = 0)
        {
            net = new LayoutModel(Path.Combine(dir, "model.onnx"), Path.Combine(dir, "model_meta.json"), threads);
            if (net.meta.task != "furniture" || net.meta.tokens == null)
                throw new InvalidDataException($"{dir}: model_meta.json is not a furniture model");
            int n = net.meta.numClasses;
            tokenClass = new int[n];
            tokenRot = new int[n];
            tokenKind = new byte[n];
            var classIndex = new Dictionary<string, int>();
            for (int c = 0; c < net.meta.classes.Length; c++)
                classIndex[net.meta.classes[c]] = c;
            foreach (ModelMeta.TokenMeta t in net.meta.tokens)
            {
                tokenKind[t.id] = (byte)(t.kind == "anchor" ? 1 : t.kind == "covered" ? 2 : 0);
                tokenClass[t.id] = t.cls != null ? classIndex[t.cls] : -1;
                tokenRot[t.id] = t.rot;
            }
            string defsPath = Path.Combine(dir, "class_defs.json");
            var settings = new DataContractJsonSerializerSettings { UseSimpleDictionaryFormat = true };
            using (var stream = File.OpenRead(defsPath))
                classDefs = (Dictionary<string, ClassDef[]>)new DataContractJsonSerializer(typeof(Dictionary<string, ClassDef[]>), settings)
                    .ReadObject(stream);
        }

        public int Size => net.Size;
        public ModelMeta Meta => net.meta;

        /// <summary>The training data's name for a room type: the room program's "prison" has no label there, barracks is closest.</summary>
        public static string DataRoomType(string type) => type == "prison" ? "barracks" : type;

        /// <summary>Room type index for the density input; unknown types get the "unknown" value.</summary>
        public int RoomTypeIndex(string type)
        {
            int i = Array.IndexOf(net.meta.roomTypes, DataRoomType(type));
            return i >= 0 ? i : net.DensityUnknown;
        }

        /// <summary>
        /// The window for a room of a layout: origin (x0, z0) in layout cells and the condition grid.
        /// inRoom, wall, door: per layout cell (size x size); cells beyond the layout are "other". Null if the room's
        /// bounding box is larger than maxSide.
        /// </summary>
        public int[] Window(int size, IList<int> roomCells, Func<int, bool> wall, Func<int, bool> door, Func<int, bool> inRoom,
            int maxSide, out int x0, out int z0)
        {
            int minX = int.MaxValue, minZ = int.MaxValue, maxX = int.MinValue, maxZ = int.MinValue;
            foreach (int i in roomCells)
            {
                int x = i % size, z = i / size;
                minX = Math.Min(minX, x);
                maxX = Math.Max(maxX, x);
                minZ = Math.Min(minZ, z);
                maxZ = Math.Max(maxZ, z);
            }
            int w = Size, h = maxZ - minZ + 1, wd = maxX - minX + 1;
            x0 = minX - (w - wd) / 2;
            z0 = minZ - (w - h) / 2;
            if (Math.Max(h, wd) > maxSide)
                return null;
            var cond = new int[w * w];
            for (int z = 0; z < w; z++)
                for (int x = 0; x < w; x++)
                {
                    int lx = x0 + x, lz = z0 + z;
                    int v = CondOther;
                    if (lx >= 0 && lz >= 0 && lx < size && lz < size)
                    {
                        int i = lz * size + lx;
                        v = inRoom(i) ? CondRoom : door(i) ? CondDoor : wall(i) ? CondWall : CondOther;
                    }
                    cond[z * w + x] = v;
                }
            return cond;
        }

        /// <summary>Samples the room and reads the pieces off the grid, largest first.</summary>
        public List<Piece> Sample(Random rng, int[] cond, int roomType, out int[] grid)
        {
            grid = net.Sample(rng, cond: cond, density: roomType);
            return Pieces(grid);
        }

        /// <summary>
        /// Pieces of a token grid: one per anchor. Covered cells join the anchor of their class they are 4-connected to
        /// (through covered cells of that class); with two anchors in one group, each cell goes to the nearer (breadth
        /// first from all anchors at once). Covered cells joined to no anchor are left out.
        /// </summary>
        public List<Piece> Pieces(int[] grid)
        {
            int w = Size;
            var owner = new int[grid.Length];
            for (int i = 0; i < owner.Length; i++)
                owner[i] = -1;
            var pieces = new List<Piece>();
            var queue = new Queue<int>();
            for (int i = 0; i < grid.Length; i++)
            {
                int t = grid[i];
                if (t < 0 || t >= tokenKind.Length || tokenKind[t] != 1)
                    continue;
                owner[i] = pieces.Count;
                pieces.Add(new Piece { cls = tokenClass[t], rot = tokenRot[t], anchor = i, cells = new List<int> { i },
                    ClassName = net.meta.classes[tokenClass[t]] });
                queue.Enqueue(i);
            }
            while (queue.Count > 0)
            {
                int i = queue.Dequeue();
                Piece p = pieces[owner[i]];
                foreach (int nb in LayoutGrid.Neighbours4(i, w))
                {
                    int t = grid[nb];
                    if (owner[nb] >= 0 || t < 0 || t >= tokenKind.Length || tokenKind[t] != 2 || tokenClass[t] != p.cls)
                        continue;
                    owner[nb] = owner[i];
                    p.cells.Add(nb);
                    queue.Enqueue(nb);
                }
            }
            pieces.Sort((a, b) => b.cells.Count.CompareTo(a.cells.Count));
            return pieces;
        }

        /// <summary>ASCII picture of a window, north at the top: room cells '.', walls '#', doors 'D', other ' ',
        /// anchors as their class's letter in upper case, covered cells in lower case.</summary>
        public string Render(int[] grid, int[] cond)
        {
            int w = Size;
            var sb = new System.Text.StringBuilder();
            for (int z = w - 1; z >= 0; z--)
            {
                var row = new System.Text.StringBuilder();
                for (int x = 0; x < w; x++)
                {
                    int i = z * w + x, t = grid[i];
                    if (t > 0 && t < tokenKind.Length && tokenKind[t] > 0)
                    {
                        char c = net.meta.CategoryChar(t) ?? '?';
                        row.Append(c);
                    }
                    else
                        row.Append(".#D "[cond[i]]);
                }
                string line = row.ToString().TrimEnd();
                if (line.Trim(' ', '#', 'D').Length > 0)
                    sb.AppendLine(line);
            }
            return sb.ToString();
        }

        public void Dispose() => net.Dispose();
    }
}
