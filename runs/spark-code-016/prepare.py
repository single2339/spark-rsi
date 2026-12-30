"""Build a diagnostic on the real grouped prefill. Use only retired development examples."""
from pathlib import Path
import difflib
import json

r = Path(__file__).parent
name = 'zig/src/families/dsv41/model.zig'
parent = Path('runs/spark-code-015/source') / name
base = Path('runs/spark-code-001/upstream') / name
before = parent.read_text()
start = before.index('    pub fn fillGroup(')
end = before.index("    /// The prompt's logits", start)
body = before[start:end]
def change(old, new):
    global body
    assert body.count(old) == 1
    body = body.replace(old, new)
change('        m.joinAhead();', '''        if (m.eh) |*eh| eh.io = null; // Use the normal service path without per-phase fences.
        try m.stream.synchronize();
        const started = m.now();
        m.joinAhead();''')
# Preserve the real prompt's replay window when verifying earlier answer positions.
change('const replay = input.seq.len -| c.window;', '''const last_prompt = std.mem.indexOfScalar(i32, input.seq, 128822) orelse return error.BadChunk;
                const replay = (last_prompt + 1) -| c.window;''')
change('        for (inputs, states, 0..) |input, *state, i| {', '''        try m.stream.synchronize();
        const backbone = m.now();
        std.debug.print("{{\\"perfect_draft_backbone_ns\\":{d},\\"rows\\":{d},\\"streams\\":{d}}}\\n", .{backbone - started, total, inputs.len});
        for (inputs, states, 0..) |input, *state, i| {''')
change('            try prompt.head(e, ch);', '''            try prompt.head(e, ch);
            const last_prompt = std.mem.indexOfScalar(i32, input.seq, 128822) orelse return error.BadChunk;
            for (last_prompt..input.seq.len) |abs| {
                var row = ch.*;
                row.n = abs - ch.start + 1;
                try prompt.head(e, &row);
                const host = try m.promptLogitsHost();
                var best: usize = 0;
                for (host[1..], 1..) |score, token| {
                    if (score > host[best]) best = token;
                }
                std.debug.print("{{\\"perfect_draft_stream\\":{d},\\"offset\\":{d},\\"token\\":{d}}}\\n", .{i, abs-last_prompt, best});
            }''')
from events import mark
model = before[:start] + mark(body) + before[end:]
patch = Path('runs/spark-code-014/service/candidate.patch').read_text()
i = patch.index('--- a/' + name + '\n')
j = patch.index('\n--- a/', i) + 1
patch = patch[:i] + ''.join(difflib.unified_diff(base.read_text().splitlines(True), model.splitlines(True),
                                           fromfile='a/' + name, tofile='b/' + name)) + patch[j:]
(r/'trace.patch').write_text(patch)
