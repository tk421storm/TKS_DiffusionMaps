using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using Microsoft.ML.OnnxRuntime;

namespace DiffusionMaps
{
    /// <summary>
    /// Sampler settings and category names written by train/export_onnx.py (model_meta.json).
    /// </summary>
    [DataContract]
    public class ModelMeta
    {
        [DataMember(Name = "window")] public int window;
        [DataMember(Name = "num_classes")] public int numClasses;
        [DataMember(Name = "mask_token")] public int maskToken;
        [DataMember(Name = "categories")] public Dictionary<string, string> categories;
        /// <summary>ASCII character per category (v2 exports); older exports have none.</summary>
        [DataMember(Name = "chars")] public Dictionary<string, string> chars;
        /// <summary>v2b: number of condition values (0 free, 1 rock, 2 unbuildable), 0 = no condition input.</summary>
        [DataMember(Name = "cond_classes")] public int condClasses;
        /// <summary>v2b: density buckets K (input 0..K-1, K = unknown), 0 = no density input.</summary>
        [DataMember(Name = "density_buckets")] public int densityBuckets;
        /// <summary>Structure-share bucket edges, K - 1 values.</summary>
        [DataMember(Name = "density_edges")] public float[] densityEdges;
        /// <summary>v4: the model takes a "whole base" flag (0 slice of a base, 1 whole base, 2 unknown).</summary>
        [DataMember(Name = "whole_input")] public bool wholeInput;
        /// <summary>v5: edge labels reach this many cells in from each window edge (train/data.py edge_index); 0 = no edge input.</summary>
        [DataMember(Name = "edge_band")] public int edgeBand;
        /// <summary>v5: quality buckets K (input 0..K-1, K-1 best, K = unknown; tools/window_quality.py); 0 = no quality input.</summary>
        [DataMember(Name = "quality_buckets")] public int qualityBuckets;
        /// <summary>v7: room types of the rooms input, in input order (RoomCounts); empty = no rooms input.</summary>
        [DataMember(Name = "rooms_input")] public string[] roomsInput;
        /// <summary>v7: rooms per type are capped at this; cap + 1 = unknown.</summary>
        [DataMember(Name = "room_cap")] public int roomCap;
        /// <summary>v8: the model takes a terrain flag (0 rebuilt, 1 true terrain, 2 unknown); the game's terrain is true.</summary>
        [DataMember(Name = "known_input")] public bool knownInput;
        /// <summary>v8: trained to dig: rock and water (condition 1) are left to the model, only condition 2 is fixed.</summary>
        [DataMember(Name = "dig")] public bool dig;
        [DataMember(Name = "logit_bias")] public float[] logitBias;
        [DataMember(Name = "adjust")] public float adjust;
        [DataMember(Name = "sampler")] public SamplerMeta sampler;
        [DataMember(Name = "epoch")] public int epoch;
        /// <summary>v5: "furniture" for the furniture model (FurnitureModel); missing for layout models.</summary>
        [DataMember(Name = "task")] public string task;
        /// <summary>Furniture model: class names, room types (the density input), and per token its kind and class.</summary>
        [DataMember(Name = "classes")] public string[] classes;
        [DataMember(Name = "room_types")] public string[] roomTypes;
        [DataMember(Name = "tokens")] public TokenMeta[] tokens;

        [DataContract]
        public class TokenMeta
        {
            [DataMember(Name = "id")] public int id;
            /// <summary>"empty", "anchor" (a piece's position cell, with rot) or "covered" (its other cells).</summary>
            [DataMember(Name = "kind")] public string kind;
            [DataMember(Name = "class")] public string cls;
            /// <summary>Anchors: RimWorld Rot4 (0 north, 1 east, 2 south, 3 west).</summary>
            [DataMember(Name = "rot")] public int rot;
        }

        [DataContract]
        public class SamplerMeta
        {
            [DataMember(Name = "steps")] public int steps;
            [DataMember(Name = "temperature")] public float temperature;
            [DataMember(Name = "conf_noise")] public float confNoise;
        }

        public static ModelMeta Load(string path)
        {
            var settings = new DataContractJsonSerializerSettings { UseSimpleDictionaryFormat = true };
            using (var stream = File.OpenRead(path))
                return (ModelMeta)new DataContractJsonSerializer(typeof(ModelMeta), settings).ReadObject(stream);
        }

        public string CategoryName(int id) =>
            categories != null && categories.TryGetValue(id.ToString(), out string name) ? name : id.ToString();

        public char? CategoryChar(int id) =>
            chars != null && chars.TryGetValue(id.ToString(), out string c) && c.Length > 0 ? c[0] : (char?)null;
    }

    /// <summary>
    /// Runs the exported layout model with ONNX Runtime on the CPU and samples category grids.
    /// A port of the MaskGIT sampler in train/diffusion.py; deterministic mode matches export_onnx.ort_sample.
    /// No game dependencies, so it can be shared with a 1.7 build and test tools.
    /// Grids are flat arrays of window * window cells, row-major, row 0 = south.
    /// v2b models also take a condition grid (0 free, 1 rock, 2 unbuildable) and a density bucket; v4 models a "whole
    /// base" flag (1 here unless asked otherwise: the game wants a whole base in the window, not a slice of a bigger one);
    /// v5 models an edge grid (what lies beyond each quarter of each window side, EdgeGrid) and a quality bucket.
    /// </summary>
    public class LayoutModel : IDisposable
    {
        public readonly ModelMeta meta;
        readonly InferenceSession session;
        readonly string[] outputNames = { "logits" };

        /// <param name="threads">ONNX Runtime intra-op threads; 0 lets it use all cores.</param>
        public LayoutModel(string onnxPath, string metaPath, int threads = 0)
        {
            meta = ModelMeta.Load(metaPath);
            var options = new SessionOptions { IntraOpNumThreads = threads };
            session = new InferenceSession(onnxPath, options);
        }

        public int Size => meta.window;

        /// <summary>The model takes a condition grid (rock and unbuildable ground).</summary>
        public bool HasCondition => meta.condClasses > 0;

        /// <summary>The model takes a density bucket.</summary>
        public bool HasDensity => meta.densityBuckets > 0;

        /// <summary>The density input for "unknown".</summary>
        public int DensityUnknown => meta.densityBuckets;

        /// <summary>The model takes the whole-base flag.</summary>
        public bool HasWhole => meta.wholeInput;

        /// <summary>The model takes the edge grid (v5).</summary>
        public bool HasEdge => meta.edgeBand > 0;

        /// <summary>The model takes a quality bucket (v5).</summary>
        public bool HasQuality => meta.qualityBuckets > 0;

        /// <summary>The quality input for "unknown".</summary>
        public int QualityUnknown => meta.qualityBuckets;

        /// <summary>The model takes room counts per type (v7).</summary>
        public bool HasRooms => meta.roomsInput != null && meta.roomsInput.Length > 0 && meta.roomCap > 0;

        /// <summary>The model takes the terrain flag (v8).</summary>
        public bool HasKnown => meta.knownInput;

        /// <summary>The model builds into rock and water itself (v8): no dig zone, a dig bias instead.</summary>
        public bool Dig => meta.dig && HasCondition;

        /// <summary>Terrain flag values (v8): the game always knows its terrain.</summary>
        public const int KnownRebuilt = 0, KnownTrue = 1, KnownUnknown = 2;

        /// <summary>
        /// The rooms input from a list of room categories (one entry per room): rooms per type in input order, capped;
        /// types not in the list are 0, categories the model doesn't have are left out. null = all unknown.
        /// </summary>
        public int[] RoomCounts(IEnumerable<string> categories)
        {
            var counts = new int[meta.roomsInput.Length];
            if (categories == null)
            {
                for (int t = 0; t < counts.Length; t++)
                    counts[t] = meta.roomCap + 1;
                return counts;
            }
            foreach (string c in categories)
            {
                int t = Array.IndexOf(meta.roomsInput, c);
                if (t >= 0 && counts[t] < meta.roomCap)
                    counts[t]++;
            }
            return counts;
        }

        /// <summary>Edge labels (train/data.py, tools/windows.py SIDE_LABELS), per quarter of each side.</summary>
        public const int EdgeBase = 0, EdgeExposed = 1, EdgeUnknown = 2, EdgeBlocked = 3;
        public static readonly string[] EdgeLabelNames = { "base", "exposed", "unknown", "blocked" };

        /// <summary>
        /// Port of train/data.py edge_index: per cell (row 0 = south) its slot side * 4 + quarter (sides N, E, S, W; N and S
        /// quarters west to east, E and W south to north), or 16 for cells `band` or more from every edge. A cell near two
        /// edges takes the nearer one (ties: N or S).
        /// </summary>
        public static int[] EdgeIndex(int w, int band)
        {
            var idx = new int[w * w];
            for (int z = 0; z < w; z++)
                for (int x = 0; x < w; x++)
                {
                    float[] d = { w - 1 - z, w - 1 - x + 0.5f, z, x + 0.5f };
                    int side = 0;
                    for (int k = 1; k < 4; k++)
                        if (d[k] < d[side])
                            side = k;
                    int along = side == 0 || side == 2 ? x : z;
                    int min = Math.Min(Math.Min(w - 1 - z, w - 1 - x), Math.Min(z, x));
                    idx[z * w + x] = min < band ? side * 4 + along * 4 / w : 16;
                }
            return idx;
        }

        /// <summary>The edge input: 1 + the label of the cell's edge quarter within the band, 0 elsewhere.
        /// labels: 16 values, side * 4 + quarter; null = no edge information (all 0, as edge_drop in training).</summary>
        public long[] EdgeGrid(int[] labels)
        {
            int w = Size;
            var grid = new long[w * w];
            if (labels == null)
                return grid;
            int[] idx = EdgeIndex(w, meta.edgeBand);
            for (int i = 0; i < grid.Length; i++)
                grid[i] = idx[i] < 16 ? labels[idx[i]] + 1 : 0;
            return grid;
        }

        /// <summary>16 labels, all the same.</summary>
        public static int[] UniformEdge(int label)
        {
            var labels = new int[16];
            for (int i = 0; i < 16; i++)
                labels[i] = label;
            return labels;
        }

        public static string RuntimeVersion => OrtEnv.Instance().GetVersionString();

        /// <summary>One forward pass: logits laid out [class, row, column].</summary>
        /// <param name="cond">condition grid, required when HasCondition</param>
        /// <param name="density">density bucket, used when HasDensity</param>
        /// <param name="whole">whole-base flag, used when HasWhole: 1 whole base, 0 slice, 2 unknown</param>
        /// <param name="edge">edge grid (EdgeGrid), used when HasEdge; null = none</param>
        /// <param name="quality">quality bucket, used when HasQuality</param>
        /// <param name="rooms">rooms per type (RoomCounts), used when HasRooms; null = all unknown</param>
        /// <param name="known">terrain flag, used when HasKnown</param>
        public float[] Logits(long[] tokens, float maskedRatio, long[] cond = null, long density = 0, long whole = 1,
            long[] edge = null, long quality = 0, long[] rooms = null, long known = KnownTrue)
        {
            int n = Size;
            var values = new List<OrtValue>();
            try
            {
                OrtValue Add(OrtValue v)
                {
                    values.Add(v);
                    return v;
                }
                var inputs = new Dictionary<string, OrtValue>
                {
                    { "tokens", Add(OrtValue.CreateTensorValueFromMemory(tokens, new long[] { 1, n, n })) },
                    { "ratio", Add(OrtValue.CreateTensorValueFromMemory(new[] { maskedRatio }, new long[] { 1 })) },
                };
                if (HasCondition)
                    inputs["cond"] = Add(OrtValue.CreateTensorValueFromMemory(cond ?? new long[n * n], new long[] { 1, n, n }));
                if (HasDensity)
                    inputs["density"] = Add(OrtValue.CreateTensorValueFromMemory(new[] { density }, new long[] { 1 }));
                if (HasWhole)
                    inputs["whole"] = Add(OrtValue.CreateTensorValueFromMemory(new[] { whole }, new long[] { 1 }));
                if (HasEdge)
                    inputs["edge"] = Add(OrtValue.CreateTensorValueFromMemory(edge ?? new long[n * n], new long[] { 1, n, n }));
                if (HasQuality)
                    inputs["quality"] = Add(OrtValue.CreateTensorValueFromMemory(new[] { quality }, new long[] { 1 }));
                if (HasRooms)
                {
                    int r = meta.roomsInput.Length;
                    long[] roomInput = rooms;
                    if (roomInput == null)
                    {
                        roomInput = new long[r];
                        for (int t = 0; t < r; t++)
                            roomInput[t] = meta.roomCap + 1;
                    }
                    inputs["rooms"] = Add(OrtValue.CreateTensorValueFromMemory(roomInput, new long[] { 1, r }));
                }
                if (HasKnown)
                    inputs["known"] = Add(OrtValue.CreateTensorValueFromMemory(new[] { known }, new long[] { 1 }));
                using (var runOptions = new RunOptions())
                using (var results = session.Run(runOptions, inputs, outputNames))
                    return results[0].GetTensorDataAsSpan<float>().ToArray();
            }
            finally
            {
                foreach (OrtValue v in values)
                    v.Dispose();
            }
        }

        /// <summary>
        /// Generates one grid.
        /// fixedCells: optional, same size as the grid; a value of 0 or more pins that cell to that category,
        /// -1 leaves it free (inpainting). deterministic: argmax picks and no confidence noise.
        /// extraBias: optional per-class values added on top of the model's logit bias (e.g. a large negative value
        /// rules a category out).
        /// cond: optional condition grid (HasCondition models): non-zero cells are fixed as empty, as in training.
        /// density: optional bucket (HasDensity models); null = unknown.
        /// whole: whole-base flag (HasWhole models): 1 whole base, 0 slice, 2 unknown.
        /// edgeLabels: 16 edge labels, side * 4 + quarter (HasEdge models); null = none.
        /// quality: bucket (HasQuality models); null = unknown.
        /// rooms: rooms per type (HasRooms models, RoomCounts); null = unknown.
        /// known: terrain flag (HasKnown models); the game's terrain is true.
        /// digBias: Dig models: added to the empty logit on rock and water cells (condition 1), which are left to the
        /// model instead of fixed; above 0 keeps more of them untouched, below 0 digs and bridges more.
        /// </summary>
        public int[] Sample(Random rng, bool deterministic = false, int[] fixedCells = null, int? steps = null, float[] extraBias = null,
            int[] cond = null, int? density = null, int whole = 1, int[] edgeLabels = null, int? quality = null,
            int[] rooms = null, int known = KnownTrue, float digBias = 0f)
        {
            int n = Size, cells = n * n, classes = meta.numClasses, mask = meta.maskToken;
            int stepCount = steps ?? meta.sampler.steps;
            float temperature = Math.Max(meta.sampler.temperature, 1e-6f);
            var bias = new float[classes];
            for (int c = 0; c < classes; c++)
                bias[c] = (meta.logitBias != null ? meta.logitBias[c] : 0f) + (extraBias != null ? extraBias[c] : 0f);

            long[] condInput = null;
            int empty = -1;
            if (HasCondition && cond != null)
            {
                condInput = new long[cells];
                for (int i = 0; i < cells; i++)
                    condInput[i] = cond[i];
                foreach (var pair in meta.categories)
                    if (pair.Value == "empty")
                        empty = int.Parse(pair.Key);
            }
            long densityInput = density ?? DensityUnknown;
            long[] edgeInput = HasEdge ? EdgeGrid(edgeLabels) : null;
            long qualityInput = quality ?? QualityUnknown;
            long[] roomsInput = null;
            if (HasRooms && rooms != null)
            {
                roomsInput = new long[rooms.Length];
                for (int t = 0; t < rooms.Length; t++)
                    roomsInput[t] = rooms[t];
            }
            bool dig = Dig && condInput != null;

            var x = new long[cells];
            for (int i = 0; i < cells; i++)
            {
                // fixed as empty: obstacles (with dig only condition 2; rock and water are the model's to build into)
                bool fixedEmpty = condInput != null && (dig ? condInput[i] == 2 : condInput[i] > 0);
                x[i] = fixedEmpty ? empty : fixedCells != null && fixedCells[i] >= 0 ? fixedCells[i] : mask;
            }
            int start = 0;
            for (int i = 0; i < cells; i++)
                if (x[i] == mask)
                    start++;

            var pick = new int[cells];
            var conf = new float[cells];
            var sorted = new float[cells];
            var logp = new float[classes];
            for (int k = 0; k < stepCount; k++)
            {
                int maskedCount = 0;
                for (int i = 0; i < cells; i++)
                    if (x[i] == mask)
                        maskedCount++;
                float[] logits = Logits(x, (float)maskedCount / cells, condInput, densityInput, whole, edgeInput, qualityInput,
                    roomsInput, known);
                double noiseScale = meta.sampler.confNoise * (1.0 - (k + 1.0) / stepCount);

                for (int i = 0; i < cells; i++)
                {
                    if (x[i] != mask)
                    {
                        conf[i] = float.PositiveInfinity;
                        continue;
                    }
                    // log-softmax over classes of (logits + bias) / temperature, in float32 steps like the
                    // Python sampler, so near-ties in confidence order the same way
                    float max = float.NegativeInfinity;
                    bool digCell = dig && digBias != 0f && condInput[i] == 1;
                    for (int c = 0; c < classes; c++)
                    {
                        // the same order of float additions as the Python samplers: logit bias, then dig bias
                        float l = logits[c * cells + i] + bias[c];
                        if (digCell && c == empty)
                            l += digBias;
                        l /= temperature;
                        logp[c] = l;
                        if (l > max)
                            max = l;
                    }
                    float sum = 0;
                    for (int c = 0; c < classes; c++)
                    {
                        logp[c] -= max;
                        sum += (float)Math.Exp(logp[c]);
                    }
                    float logSum = (float)Math.Log(sum);
                    int chosen = 0;
                    if (deterministic)
                    {
                        // first index of the maximum, as torch.max / numpy argmax
                        for (int c = 1; c < classes; c++)
                            if (logp[c] > logp[chosen])
                                chosen = c;
                    }
                    else
                    {
                        double u = rng.NextDouble(), acc = 0;
                        for (chosen = 0; chosen < classes - 1; chosen++)
                        {
                            acc += Math.Exp(logp[chosen] - logSum);
                            if (u < acc)
                                break;
                        }
                    }
                    pick[i] = chosen;
                    double c0 = logp[chosen] - logSum;
                    if (!deterministic)
                    {
                        double g = Math.Max(rng.NextDouble(), 1e-20);
                        c0 += noiseScale * -Math.Log(-Math.Log(g));   // Gumbel noise, fades out over the steps
                    }
                    conf[i] = (float)c0;
                }

                // keep the least confident cells hidden: cos schedule over the free cells
                long keepHidden = (long)Math.Floor(Math.Cos((k + 1.0) / stepCount * Math.PI / 2) * start);
                float kth = float.NegativeInfinity;
                if (keepHidden > 0)
                {
                    Array.Copy(conf, sorted, cells);
                    Array.Sort(sorted);
                    kth = sorted[Math.Min(keepHidden, cells - 1)];
                }
                for (int i = 0; i < cells; i++)
                    if (x[i] == mask && !(keepHidden > 0 && conf[i] < kth))
                        x[i] = pick[i];
            }

            var grid = new int[cells];
            for (int i = 0; i < cells; i++)
                grid[i] = (int)x[i];
            return grid;
        }

        /// <summary>Digits of the deterministic reference files (train/ort_reference.py).</summary>
        public const string Base36 = "0123456789abcdefghijklmnopqrstuvwxyz";

        /// <summary>train/export_onnx.py REFERENCE_DENSITY.</summary>
        public const int ReferenceDensity = 2;

        /// <summary>train/ort_reference.py REFERENCE_QUALITY (the best bucket).</summary>
        public const int ReferenceQuality = 3;

        /// <summary>train/export_onnx.py REFERENCE_DIG_BIAS (Dig models).</summary>
        public const float ReferenceDigBias = 1f;

        /// <summary>train/export_onnx.py REFERENCE_ROOMS (HasRooms models).</summary>
        public int[] ReferenceRooms()
        {
            var list = new List<string>();
            foreach (var (type, count) in new[] { ("bedroom", 3), ("dining", 1), ("kitchen", 1), ("storage", 1), ("workshop", 1) })
                for (int k = 0; k < count; k++)
                    list.Add(type);
            return RoomCounts(list);
        }

        /// <summary>train/export_onnx.py reference_edge: the east side blocked (the reference scene's rock), the rest exposed.</summary>
        public static int[] ReferenceEdge()
        {
            int[] labels = UniformEdge(EdgeExposed);
            for (int q = 0; q < 4; q++)
                labels[4 + q] = EdgeBlocked;
            return labels;
        }

        /// <summary>
        /// train/export_onnx.py reference_scene: rock in the 10 easternmost columns, unbuildable ground in the south-west
        /// corner (rows 0-4, columns 0-19).
        /// </summary>
        public static int[] ReferenceScene(int w)
        {
            var cond = new int[w * w];
            for (int z = 0; z < w; z++)
                for (int x = 0; x < w; x++)
                    cond[z * w + x] = x >= w - 10 ? 1 : z < 5 && x < 20 ? 2 : 0;
            return cond;
        }

        public void Dispose() => session.Dispose();
    }
}
