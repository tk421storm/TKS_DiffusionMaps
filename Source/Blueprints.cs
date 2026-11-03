using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Xml;

namespace DiffusionMaps
{
    /// <summary>The &lt;snapshot&gt; and &lt;world&gt; attributes of a RealRuins blueprint (.bp).</summary>
    public class BlueprintHeader
    {
        public string path, name, version, biome, seed;
        /// <summary>Capture rectangle on the source map: the home area's bounding box.</summary>
        public int x, z, width, height;
        public int mapSize, inGameYear, tile;
        /// <summary>Planet coverage, 0-1.</summary>
        public float coverage;
    }

    public struct BlueprintThing
    {
        public string def, stuff;
        public int stack;
        public bool wall, door;
    }

    /// <summary>One recorded cell; cells are only written when they hold something (player terrain, any roof, things).</summary>
    public class BlueprintCell
    {
        public int x, z;
        /// <summary>Player-buildable terrain (floors, bridges) or null.</summary>
        public string terrain;
        /// <summary>Any roof, natural or constructed.</summary>
        public bool roof;
        public readonly List<BlueprintThing> things = new List<BlueprintThing>();
    }

    /// <summary>
    /// Streaming reader for RealRuins blueprints (gzipped or plain XML, as written by RealRuins' SnapshotGenerator; see
    /// tools/rr_snapshot.py). Many uploads are truncated (RealRuins 1.6 loses the tail of every file): reading stops at the
    /// break and the last, possibly partial, cell is dropped.
    /// </summary>
    public static class BlueprintReader
    {
        public static IEnumerable<string> Files(string dir) =>
            Directory.Exists(dir) ? Directory.EnumerateFiles(dir, "*.bp", SearchOption.AllDirectories) : new string[0];

        static XmlReader Open(string path)
        {
            Stream s = File.OpenRead(path);
            int b0 = s.ReadByte(), b1 = s.ReadByte();
            s.Position = 0;
            if (b0 == 0x1f && b1 == 0x8b)
                s = new GZipStream(s, CompressionMode.Decompress);
            return XmlReader.Create(s, new XmlReaderSettings { IgnoreWhitespace = true, CloseInput = true, DtdProcessing = DtdProcessing.Ignore });
        }

        static int Int(XmlReader r, string name, int fallback = 0) =>
            int.TryParse(r.GetAttribute(name), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : fallback;

        /// <summary>Header only; null if the file doesn't start with a snapshot.</summary>
        public static BlueprintHeader ReadHeader(string path)
        {
            BlueprintHeader header = null;
            Read(path, h => header = h, null, headerOnly: true);
            return header;
        }

        /// <summary>Reads the header and every complete cell. Returns false if the file was truncated.</summary>
        public static bool Read(string path, Action<BlueprintHeader> onHeader, Action<BlueprintCell> onCell, bool headerOnly = false)
        {
            BlueprintHeader header = null;
            BlueprintCell cell = null;
            try
            {
                using (XmlReader r = Open(path))
                {
                    while (r.Read())
                    {
                        if (r.NodeType == XmlNodeType.EndElement && r.Name == "cell" && cell != null)
                        {
                            onCell?.Invoke(cell);
                            cell = null;
                            continue;
                        }
                        if (r.NodeType != XmlNodeType.Element)
                            continue;
                        switch (r.Name)
                        {
                            case "snapshot":
                                header = new BlueprintHeader
                                {
                                    path = path, name = Path.GetFileNameWithoutExtension(path), version = r.GetAttribute("version"),
                                    biome = r.GetAttribute("biomeDef"), x = Int(r, "x"), z = Int(r, "z"), width = Int(r, "width"),
                                    height = Int(r, "height"), mapSize = Int(r, "mapSize"), inGameYear = Int(r, "inGameYear", 5600),
                                };
                                break;
                            case "world":
                                if (header == null)
                                    return true;
                                header.seed = r.GetAttribute("seed");
                                header.tile = Int(r, "tile", -1);
                                float.TryParse(r.GetAttribute("percentage"), NumberStyles.Float, CultureInfo.InvariantCulture, out header.coverage);
                                onHeader?.Invoke(header);
                                if (headerOnly)
                                    return true;
                                break;
                            case "cell":
                                cell = new BlueprintCell { x = Int(r, "x"), z = Int(r, "z") };
                                if (r.IsEmptyElement)
                                {
                                    onCell?.Invoke(cell);
                                    cell = null;
                                }
                                break;
                            case "terrain":
                                if (cell != null && r.Depth == 2)
                                    cell.terrain = r.GetAttribute("def");
                                break;
                            case "roof":
                                if (cell != null && r.Depth == 2)
                                    cell.roof = true;
                                break;
                            case "item":
                                // depth 2 = directly in the cell; deeper items are a pawn's or corpse's apparel
                                if (cell != null && r.Depth == 2)
                                    cell.things.Add(new BlueprintThing
                                    {
                                        def = r.GetAttribute("def"), stuff = r.GetAttribute("stuffDef"), stack = Int(r, "stackCount", 1),
                                        wall = r.GetAttribute("actsAsWall") == "1", door = r.GetAttribute("isDoor") == "1",
                                    });
                                break;
                        }
                    }
                }
                return true;
            }
            catch (Exception e) when (e is XmlException || e is EndOfStreamException || e is InvalidDataException)
            {
                return false;
            }
        }
    }
}
