struct Params {
    state: array<u32, 5>,
    tail_words: array<u32, 64>,
    expected: array<u32, 5>,
    mask: array<u32, 5>,
    num_tail_blocks: u32,
    nonce_word_idx: u32,
    batch_offset_lo: u32,
    batch_offset_hi: u32,
};

struct Result {
    found: atomic<u32>,
    nonce_lo: u32,
    nonce_hi: u32,
};

@group(0) @binding(0) var<storage, read> params: Params;
@group(0) @binding(1) var<storage, read_write> result: Result;

fn rotl(x: u32, n: u32) -> u32 {
    return (x << n) | (x >> (32u - n));
}

fn u32_to_hex_words(val: u32) -> vec2<u32> {
    var w0: u32 = 0u;
    var w1: u32 = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let nib0 = (val >> (28u - i * 4u)) & 0xfu;
        let c0 = select(48u + nib0, 87u + nib0, nib0 >= 10u);
        w0 = w0 | (c0 << (24u - i * 8u));

        let nib1 = (val >> (12u - i * 4u)) & 0xfu;
        let c1 = select(48u + nib1, 87u + nib1, nib1 >= 10u);
        w1 = w1 | (c1 << (24u - i * 8u));
    }
    return vec2<u32>(w0, w1);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (atomicLoad(&result.found) != 0u) {
        return;
    }

    let lo = params.batch_offset_lo + gid.x;
    let carry = select(0u, 1u, lo < params.batch_offset_lo);
    let hi = params.batch_offset_hi + carry;

    let hex_hi = u32_to_hex_words(hi);
    let hex_lo = u32_to_hex_words(lo);
    let n_idx = params.nonce_word_idx;

    var h0 = params.state[0];
    var h1 = params.state[1];
    var h2 = params.state[2];
    var h3 = params.state[3];
    var h4 = params.state[4];

    for (var blk: u32 = 0u; blk < params.num_tail_blocks; blk = blk + 1u) {
        var w: array<u32, 80>;
        let base = blk * 16u;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let word_pos = base + i;
            if (word_pos == n_idx) {
                w[i] = hex_hi.x;
            } else if (word_pos == n_idx + 1u) {
                w[i] = hex_hi.y;
            } else if (word_pos == n_idx + 2u) {
                w[i] = hex_lo.x;
            } else if (word_pos == n_idx + 3u) {
                w[i] = hex_lo.y;
            } else {
                w[i] = params.tail_words[word_pos];
            }
        }

        for (var i: u32 = 16u; i < 80u; i = i + 1u) {
            w[i] = rotl(w[i - 3u] ^ w[i - 8u] ^ w[i - 14u] ^ w[i - 16u], 1u);
        }

        var a = h0;
        var b = h1;
        var c = h2;
        var d = h3;
        var e = h4;

        for (var i: u32 = 0u; i < 80u; i = i + 1u) {
            var f: u32;
            var k: u32;
            if (i < 20u) {
                f = (b & c) | ((~b) & d);
                k = 0x5a827999u;
            } else if (i < 40u) {
                f = b ^ c ^ d;
                k = 0x6ed9eba1u;
            } else if (i < 60u) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8f1bbcdcu;
            } else {
                f = b ^ c ^ d;
                k = 0xca62c1d6u;
            }
            let temp = rotl(a, 5u) + f + e + k + w[i];
            e = d;
            d = c;
            c = rotl(b, 30u);
            b = a;
            a = temp;
        }

        h0 = h0 + a;
        h1 = h1 + b;
        h2 = h2 + c;
        h3 = h3 + d;
        h4 = h4 + e;
    }

    if (((h0 & params.mask[0]) == params.expected[0]) &&
        ((h1 & params.mask[1]) == params.expected[1]) &&
        ((h2 & params.mask[2]) == params.expected[2]) &&
        ((h3 & params.mask[3]) == params.expected[3]) &&
        ((h4 & params.mask[4]) == params.expected[4])) {
        if (atomicExchange(&result.found, 1u) == 0u) {
            result.nonce_lo = lo;
            result.nonce_hi = hi;
        }
    }
}
