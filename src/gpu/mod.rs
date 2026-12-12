use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Precomputed SHA-1 state and tail words: (mid_state, tail_words, num_tail_blocks, nonce_word_idx).
pub type PreparedTail = ([u32; 5], Vec<u32>, u32, u32);

/// Parameters for a GPU vanity hash search job.
pub struct GpuSearchJob<'a> {
    pub mid_state: [u32; 5],
    pub tail_words: &'a [u32],
    pub num_tail_blocks: u32,
    pub nonce_word_idx: u32,
    pub expected: [u32; 5],
    pub mask: [u32; 5],
    pub max_attempts: Option<u64>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShaderHeader {
    state: [u32; 5],
    expected: [u32; 5],
    mask: [u32; 5],
    num_tail_blocks: u32,
    nonce_word_idx: u32,
    batch_offset_lo: u32,
    batch_offset_hi: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShaderResult {
    found: u32,
    nonce_lo: u32,
    nonce_hi: u32,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuContext {
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::init_async())
    }

    async fn init_async() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No compatible Vulkan/GPU adapter found".to_string())?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("git-vanity-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("Failed to create GPU device: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sha1-vanity-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sha1-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sha1-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sha1-compute-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
        })
    }

    pub fn search(
        &self,
        job: &GpuSearchJob<'_>,
        cancel: &Arc<AtomicBool>,
        progress: &Arc<AtomicU64>,
    ) -> Option<String> {
        const WORKGROUPS: u32 = 16_384;
        const THREADS_PER_GROUP: u64 = 256;
        const BATCH_SIZE: u64 = (WORKGROUPS as u64) * THREADS_PER_GROUP;

        let result_init = ShaderResult {
            found: 0,
            nonce_lo: 0,
            nonce_hi: 0,
        };

        let result_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("result-buffer"),
                contents: bytemuck::bytes_of(&result_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging-buffer"),
            size: std::mem::size_of::<ShaderResult>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut offset: u64 = 0;

        while !cancel.load(Ordering::Relaxed)
            && !job
                .max_attempts
                .is_some_and(|m| progress.load(Ordering::Relaxed) >= m)
        {
            let header = ShaderHeader {
                state: job.mid_state,
                expected: job.expected,
                mask: job.mask,
                num_tail_blocks: job.num_tail_blocks,
                nonce_word_idx: job.nonce_word_idx,
                batch_offset_lo: offset as u32,
                batch_offset_hi: (offset >> 32) as u32,
            };

            let mut param_bytes = Vec::with_capacity(
                std::mem::size_of::<ShaderHeader>() + std::mem::size_of_val(job.tail_words),
            );
            param_bytes.extend_from_slice(bytemuck::bytes_of(&header));
            param_bytes.extend_from_slice(bytemuck::cast_slice(job.tail_words));

            let param_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("param-buffer"),
                    contents: &param_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });

            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sha1-bind-group"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: result_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sha1-encoder"),
                });

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sha1-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                cpass.dispatch_workgroups(WORKGROUPS, 1, 1);
            }

            encoder.copy_buffer_to_buffer(
                &result_buf,
                0,
                &staging_buf,
                0,
                std::mem::size_of::<ShaderResult>() as u64,
            );

            self.queue.submit(Some(encoder.finish()));

            let slice = staging_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);

            if rx.recv().ok().and_then(Result::ok).is_some() {
                let data = slice.get_mapped_range();
                let res: &ShaderResult = bytemuck::from_bytes(&data);
                if res.found != 0 {
                    let winning_nonce = ((res.nonce_hi as u64) << 32) | (res.nonce_lo as u64);
                    let batch_attempts = (winning_nonce.saturating_sub(offset) + 1).min(BATCH_SIZE);
                    progress.fetch_add(batch_attempts, Ordering::Relaxed);
                    drop(data);
                    staging_buf.unmap();
                    cancel.store(true, Ordering::Relaxed);
                    return Some(format!("{winning_nonce:016x}"));
                }
                drop(data);
            }
            staging_buf.unmap();
            progress.fetch_add(BATCH_SIZE, Ordering::Relaxed);

            offset = offset.wrapping_add(BATCH_SIZE);
        }

        None
    }
}

pub fn compile_hex_bitmask(
    prefix: Option<&str>,
    suffix: Option<&str>,
) -> Result<([u32; 5], [u32; 5]), String> {
    let mut target = [0u32; 5];
    let mut mask = [0u32; 5];

    if let Some(p) = prefix {
        if p.len() > 40 {
            return Err("Prefix cannot exceed 40 hex characters".into());
        }
        for (idx, ch) in p.chars().enumerate() {
            if ch == 'x' || ch == 'X' || ch == '?' {
                continue;
            }
            let nibble = ch
                .to_digit(16)
                .ok_or_else(|| format!("Invalid hex char: {ch}"))?;
            let word = idx / 8;
            let shift = 28 - (idx % 8) * 4;
            target[word] |= nibble << shift;
            mask[word] |= 0xf << shift;
        }
    }

    if let Some(s) = suffix {
        if s.len() > 40 {
            return Err("Suffix cannot exceed 40 hex characters".into());
        }
        let start = 40 - s.len();
        for (offset, ch) in s.chars().enumerate() {
            if ch == 'x' || ch == 'X' || ch == '?' {
                continue;
            }
            let nibble = ch
                .to_digit(16)
                .ok_or_else(|| format!("Invalid hex char: {ch}"))?;
            let idx = start + offset;
            let word = idx / 8;
            let shift = 28 - (idx % 8) * 4;
            target[word] |= nibble << shift;
            mask[word] |= 0xf << shift;
        }
    }

    Ok((target, mask))
}

pub fn prepare_sha1_tail(prefix_bytes: &[u8], suffix_bytes: &[u8]) -> Result<PreparedTail, String> {
    let mut state: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];

    let full_blocks = prefix_bytes.len() / 64;
    for b in 0..full_blocks {
        let mut block = [0u32; 16];
        for (i, word) in block.iter_mut().enumerate() {
            let off = b * 64 + i * 4;
            *word = u32::from_be_bytes([
                prefix_bytes[off],
                prefix_bytes[off + 1],
                prefix_bytes[off + 2],
                prefix_bytes[off + 3],
            ]);
        }
        sha1_compress(&mut state, &block);
    }

    let rem_prefix = &prefix_bytes[full_blocks * 64..];
    if !rem_prefix.len().is_multiple_of(4) {
        return Err("Prefix remainder before 16-byte nonce must be 4-byte aligned".into());
    }

    let nonce_word_idx = (rem_prefix.len() / 4) as u32;
    let total_msg_len = prefix_bytes.len() + 16 + suffix_bytes.len();
    let tail_unpadded_len = rem_prefix.len() + 16 + suffix_bytes.len();
    let num_tail_blocks = ((tail_unpadded_len + 9).div_ceil(64)) as u32;

    let total_tail_bytes = (num_tail_blocks as usize) * 64;
    let mut tail_buf = vec![0u8; total_tail_bytes];
    tail_buf[..rem_prefix.len()].copy_from_slice(rem_prefix);
    let after_nonce = rem_prefix.len() + 16;
    tail_buf[after_nonce..after_nonce + suffix_bytes.len()].copy_from_slice(suffix_bytes);
    tail_buf[after_nonce + suffix_bytes.len()] = 0x80;

    let bit_len = (total_msg_len as u64) * 8;
    tail_buf[total_tail_bytes - 8..total_tail_bytes].copy_from_slice(&bit_len.to_be_bytes());

    let mut tail_words = vec![0u32; (num_tail_blocks as usize) * 16];
    for (i, word) in tail_words.iter_mut().enumerate() {
        let off = i * 4;
        *word = u32::from_be_bytes([
            tail_buf[off],
            tail_buf[off + 1],
            tail_buf[off + 2],
            tail_buf[off + 3],
        ]);
    }

    Ok((state, tail_words, num_tail_blocks, nonce_word_idx))
}

fn sha1_compress(state: &mut [u32; 5], block: &[u32; 16]) {
    let mut w = [0u32; 80];
    w[..16].copy_from_slice(block);
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }

    let [mut a, mut b, mut c, mut d, mut e] = *state;
    for (i, &word) in w.iter().enumerate() {
        let (f, k) = match i {
            0..=19 => ((b & c) | ((!b) & d), 0x5a827999u32),
            20..=39 => (b ^ c ^ d, 0x6ed9eba1u32),
            40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdcu32),
            _ => (b ^ c ^ d, 0xca62c1d6u32),
        };
        let temp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(word);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = temp;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha1::{Digest, Sha1};

    #[test]
    fn test_compile_hex_bitmask_prefix_and_suffix() {
        let (target, mask) = compile_hex_bitmask(Some("cafe"), Some("dead")).unwrap();
        assert_eq!(target[0], 0xcafe_0000);
        assert_eq!(mask[0], 0xffff_0000);
        assert_eq!(target[4], 0x0000_dead);
        assert_eq!(mask[4], 0x0000_ffff);
    }

    #[test]
    fn test_compile_hex_bitmask_wildcards() {
        let (target, mask) = compile_hex_bitmask(Some("c?fX"), None).unwrap();
        assert_eq!(target[0], 0xc0f0_0000);
        assert_eq!(mask[0], 0xf0f0_0000);
    }

    #[test]
    fn test_compile_hex_bitmask_rejects_invalid() {
        assert!(compile_hex_bitmask(Some("zzzz"), None).is_err());
        assert!(compile_hex_bitmask(Some(&"a".repeat(41)), None).is_err());
        assert!(compile_hex_bitmask(None, Some(&"b".repeat(41))).is_err());
    }

    #[test]
    fn test_prepare_sha1_tail_matches_reference_sha1() {
        let prefix = b"commit 512\0tree 0123456789abcdef0123456789abcdef01234567\nauthor A <a@b> 1 +0\nx-nonce    ";
        assert_eq!(prefix.len() % 4, 0);
        let nonce = b"00000000deadbeef";
        let suffix = format!("\n\n{}\n", "x".repeat(450)).into_bytes();

        let (mut state, mut tail_words, num_tail_blocks, nonce_word_idx) =
            prepare_sha1_tail(prefix, &suffix).unwrap();
        assert!(num_tail_blocks >= 8);

        let idx = nonce_word_idx as usize;
        for i in 0..4 {
            let off = i * 4;
            tail_words[idx + i] =
                u32::from_be_bytes([nonce[off], nonce[off + 1], nonce[off + 2], nonce[off + 3]]);
        }

        for blk in 0..(num_tail_blocks as usize) {
            let mut block = [0u32; 16];
            block.copy_from_slice(&tail_words[blk * 16..(blk + 1) * 16]);
            sha1_compress(&mut state, &block);
        }

        let mut gpu_digest = [0u8; 20];
        for (i, word) in state.iter().enumerate() {
            gpu_digest[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }

        let mut full = Vec::new();
        full.extend_from_slice(prefix);
        full.extend_from_slice(nonce);
        full.extend_from_slice(&suffix);
        let ref_digest: [u8; 20] = Sha1::digest(&full).into();

        assert_eq!(gpu_digest, ref_digest);
    }
}
