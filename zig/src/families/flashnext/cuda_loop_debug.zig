//! TF_FLASHNEXT_LOOP_DEBUG: --loop-adapter's pieces switched off one by one, and host probes of the streams.
const std = @import("std");

/// Bits of the mask; 0 runs the adapter as trained.
pub const no_core_lora: u32 = 1;
pub const no_coda_lora: u32 = 2;
pub const no_entry: u32 = 4;
pub const no_mixer: u32 = 8;
pub const no_shared: u32 = 16;
pub const no_router: u32 = 32;
pub const no_out: u32 = 64;
pub const no_in: u32 = 128;
/// The entry's output replaced by the anchor itself: with no mixer and no core LoRAs pass 1 recomputes pass 0.
pub const anchor_reset: u32 = 256;
pub const probe: u32 = 512;
/// Only pass 0 and the coda run (the schedule's extra passes skipped).
pub const skip_extra: u32 = 1024;
/// The shared expert recomputed without its LoRAs (checks the recompute against the stock slot).
pub const shared_plain: u32 = 2048;

/// The mask re-read from /tmp/tf_loop_debug at every forward (one server, many masks).
pub const from_file: u32 = 4096;

pub var mask: u32 = 0;
/// Forward calls left to probe (the prompt's and the first decode rounds').
pub var probes_left: u32 = 3;

pub fn load() void {
    mask = @import("sys").environment.read(u32, "TF_FLASHNEXT_LOOP_DEBUG", 0) catch 0;
    if (mask != 0) std.log.warn("flashnext: TF_FLASHNEXT_LOOP_DEBUG={d}: the loop adapter runs with checks", .{mask});
}

pub fn reload(io: anytype, gpa: std.mem.Allocator) void {
    if (!on(from_file)) return;
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/tmp/tf_loop_debug", gpa, .limited(64)) catch return;
    defer gpa.free(text);
    const v = std.fmt.parseInt(u32, std.mem.trim(u8, text, " \t\r\n"), 10) catch return;
    const next = v | from_file;
    if (next != mask) {
        std.debug.print("loopdbg mask {d}\n", .{v});
        if (v & probe != 0) probes_left = 3;
    }
    mask = next;
}

pub fn on(bit: u32) bool {
    return mask & bit != 0;
}

/// Whether a LoRA on `t` (by name) at a coda layer or a core pass runs under the mask.
pub fn loraOn(coda: bool, name: []const u8) bool {
    if (on(if (coda) no_coda_lora else no_core_lora)) return false;
    const out = std.mem.endsWith(u8, name, "out_proj") or std.mem.endsWith(u8, name, "o_proj");
    const router = std.mem.eql(u8, name, "mlp.gate");
    const shared = std.mem.indexOf(u8, name, "shared_expert") != null;
    if (out and on(no_out)) return false;
    if (router and on(no_router)) return false;
    if (shared and (on(no_shared) or on(shared_plain))) return false;
    if (!out and !router and !shared and on(no_in)) return false;
    return true;
}

/// rows x cols values (bf16 when `half`, else fp32) at `src`, `ld` elements a row, into host fp32.
pub fn fetch(pass: anytype, src: u64, half: bool, rows: usize, cols: usize, ld: usize, out: []f32) !void {
    try pass.stream.synchronize();
    const d = pass.stream.d;
    const elem: usize = if (half) 2 else 4;
    var raw: [4 * 16384]u8 = undefined;
    if (cols * elem > raw.len) return error.LoopDebugRowTooWide;
    for (0..rows) |r| {
        try d.check(d.api.cuMemcpyDtoH_v2(&raw, src + r * ld * elem, cols * elem), "cuMemcpyDtoH");
        for (0..cols) |c| out[r * cols + c] = if (half) @bitCast(@as(u32, std.mem.readInt(u16, raw[c * 2 ..][0..2], .little)) << 16) else @bitCast(std.mem.readInt(u32, raw[c * 4 ..][0..4], .little));
    }
}

pub fn rms(v: []const f32) f64 {
    var s: f64 = 0;
    for (v) |x| s += @as(f64, x) * x;
    return @sqrt(s / @as(f64, @floatFromInt(@max(v.len, 1))));
}

pub fn rmsDiff(a: []const f32, b: []const f32) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += (@as(f64, y) - x) * (@as(f64, y) - x);
    return @sqrt(s / @as(f64, @floatFromInt(@max(a.len, 1))));
}

/// The last row's four stream RMS of the bf16 streams at `h` (wide columns).
pub fn streams(pass: anytype, h: u64, row: usize, wide: usize, label: []const u8, layer: usize, p: usize) !void {
    var buf: [10240]f32 = undefined;
    try fetch(pass, h + row * wide * 2, true, 1, wide, wide, buf[0..wide]);
    const q = wide / 4;
    var finite = true;
    for (buf[0..wide]) |x| finite = finite and std.math.isFinite(x);
    std.debug.print("loopdbg {s} L{d} p{d} row{d} rms {d:.4} {d:.4} {d:.4} {d:.4} first {d:.4} {d:.4} finite {}\n", .{ label, layer, p, row, rms(buf[0..q]), rms(buf[q .. 2 * q]), rms(buf[2 * q .. 3 * q]), rms(buf[3 * q .. wide]), buf[0], buf[1], finite });
}
