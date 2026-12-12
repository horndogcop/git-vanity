use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use crate::commit::CommitObject;
use crate::gpu::{compile_hex_bitmask, prepare_sha1_tail, GpuContext, GpuSearchJob};
use crate::hasher::IncrementalHasher;
use crate::nonce::{generate_nonce, nonce_len};
use crate::pattern::{MatchPosition, Pattern};

/// Result from a successful search.
pub struct SearchResult {
    /// The raw commit content (without "commit <len>\0" prefix)
    pub content: Vec<u8>,
    /// The matching hash as hex string
    pub hash_hex: String,
    /// Total attempts across all threads
    pub total_attempts: u64,
}

/// Configuration for the worker pool.
pub struct WorkerConfig {
    pub threads: usize,
    pub max_attempts: Option<u64>,
    pub timeout_ms: u64,
    pub position: MatchPosition,
    pub use_gpu: bool,
}

/// Build prefix and suffix byte vectors from a commit using iterator chains.
fn build_commit_parts(commit: &CommitObject) -> (Vec<u8>, Vec<u8>) {
    let prefix: Vec<u8> = commit
        .header_lines
        .iter()
        .flat_map(|line| line.as_bytes().iter().chain(std::iter::once(&b'\n')))
        .chain(b"x-nonce ".iter())
        .copied()
        .collect();

    let suffix: Vec<u8> = b"\n\n"
        .iter()
        .chain(commit.message.as_bytes().iter())
        .copied()
        .collect();

    (prefix, suffix)
}

/// Reconstruct full commit content from parts + nonce.
fn assemble_content(prefix: &[u8], nonce: &[u8], suffix: &[u8]) -> Vec<u8> {
    prefix
        .iter()
        .chain(nonce.iter())
        .chain(suffix.iter())
        .copied()
        .collect()
}

/// Check if the search should stop (found or max attempts reached).
#[inline]
fn should_stop(found: &AtomicBool, total: &AtomicU64, max: Option<u64>) -> bool {
    found.load(Ordering::Relaxed) || max.is_some_and(|m| total.load(Ordering::Relaxed) >= m)
}

/// Convert supported Pattern + MatchPosition into a 160-bit (target, mask) pair for the GPU shader.
fn pattern_to_gpu_bitmask(
    pattern: &Pattern,
    position: MatchPosition,
) -> Option<([u32; 5], [u32; 5])> {
    match pattern {
        Pattern::Prefix(nibbles) => {
            let hex_str: String = nibbles
                .iter()
                .map(|n| char::from_digit(*n as u32, 16).unwrap())
                .collect();
            match position {
                MatchPosition::Start => compile_hex_bitmask(Some(&hex_str), None).ok(),
                MatchPosition::End => compile_hex_bitmask(None, Some(&hex_str)).ok(),
                MatchPosition::Contains => None,
            }
        }
        _ => None,
    }
}

/// Prepare Git object bytes (`commit <len>\0` + headers + padded `x-nonce `)
/// so the 16-byte hex nonce is 4-byte aligned and fits in a single final 64-byte SHA-1 block.
type AlignedGitParts = (Vec<u8>, Vec<u8>, Vec<u8>);

fn build_aligned_git_object_parts(commit: &CommitObject) -> Result<AlignedGitParts, String> {
    let (base_prefix, suffix_bytes) = build_commit_parts(commit);
    let nonce_bytes = 16usize;

    // Find padding spaces after `x-nonce ` (valid in Git commit headers) so that:
    // 1) total Git object prefix length is a multiple of 4 bytes
    // 2) remainder in final 64-byte SHA-1 block + 16-byte nonce + suffix + 9-byte SHA-1 trailer <= 64
    let mut chosen = None;
    for pad_spaces in 0..64usize {
        let content_len = base_prefix.len() + pad_spaces + nonce_bytes + suffix_bytes.len();
        let git_hdr = format!("commit {content_len}\0");
        let full_prefix_len = git_hdr.len() + base_prefix.len() + pad_spaces;
        let rem_in_block = full_prefix_len % 64;
        let tail_blocks = (rem_in_block + nonce_bytes + suffix_bytes.len() + 9).div_ceil(64);
        if rem_in_block % 4 == 0 && tail_blocks <= 4 {
            chosen = Some((git_hdr, pad_spaces));
            break;
        }
    }

    let (git_hdr, pad_spaces) = chosen.ok_or_else(|| {
        "Could not align commit object to 64-byte SHA-1 block boundary".to_string()
    })?;

    let mut aligned_content_prefix = base_prefix;
    aligned_content_prefix.extend(std::iter::repeat_n(b' ', pad_spaces));

    let mut full_git_prefix = git_hdr.into_bytes();
    full_git_prefix.extend_from_slice(&aligned_content_prefix);

    Ok((full_git_prefix, aligned_content_prefix, suffix_bytes))
}

/// GPU-accelerated search using Vulkan / wgpu.
fn search_gpu(
    commit: &CommitObject,
    target: [u32; 5],
    mask: [u32; 5],
    config: &WorkerConfig,
    progress: Arc<AtomicU64>,
) -> Result<SearchResult, String> {
    let gpu = GpuContext::new()?;
    let (full_git_prefix, aligned_content_prefix, suffix_bytes) =
        build_aligned_git_object_parts(commit)?;
    let (mid_state, tail_words, num_tail_blocks, nonce_word_idx) =
        prepare_sha1_tail(&full_git_prefix, &suffix_bytes)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_timeout = Arc::clone(&cancel);
    let timeout_ms = config.timeout_ms;
    thread::spawn(move || {
        thread::sleep(std::time::Duration::from_millis(timeout_ms));
        cancel_timeout.store(true, Ordering::Relaxed);
    });

    let job = GpuSearchJob {
        mid_state,
        tail_words: &tail_words,
        num_tail_blocks,
        nonce_word_idx,
        expected: target,
        mask,
        max_attempts: config.max_attempts,
    };
    let winning_nonce = gpu.search(&job, &cancel, &progress);

    if let Some(nonce_hex) = winning_nonce {
        let content =
            assemble_content(&aligned_content_prefix, nonce_hex.as_bytes(), &suffix_bytes);
        let mut full_obj = format!("commit {}\0", content.len()).into_bytes();
        full_obj.extend_from_slice(&content);

        use sha1::{Digest, Sha1};
        let digest = Sha1::digest(&full_obj);
        let total = progress.load(Ordering::Relaxed);
        Ok(SearchResult {
            content,
            hash_hex: hex::encode(digest),
            total_attempts: total,
        })
    } else {
        let total = progress.load(Ordering::Relaxed);
        Err(format!(
            "No GPU match found after {} attempts (timeout reached)",
            total
        ))
    }
}

/// Multi-threaded brute-force coordinator (dispatches to Vulkan GPU if enabled and supported).
pub fn search(
    commit: &CommitObject,
    pattern: &Pattern,
    config: &WorkerConfig,
    progress: Option<Arc<AtomicU64>>,
) -> Result<SearchResult, String> {
    let total_attempts = progress.unwrap_or_else(|| Arc::new(AtomicU64::new(0)));

    if config.use_gpu {
        if let Some((target, mask)) = pattern_to_gpu_bitmask(pattern, config.position) {
            match search_gpu(commit, target, mask, config, Arc::clone(&total_attempts)) {
                Ok(res) => return Ok(res),
                Err(err) => {
                    eprintln!("Warning: GPU search unavailable ({err}), falling back to CPU...");
                }
            }
        }
    }

    let (prefix_bytes, suffix_bytes) = build_commit_parts(commit);
    let incremental = IncrementalHasher::new(&prefix_bytes, &suffix_bytes, nonce_len());

    let found = Arc::new(AtomicBool::new(false));
    let batch_size: u64 = 65536;

    let pattern = pattern.clone();
    let max_attempts = config.max_attempts;
    let position = config.position;

    let handles: Vec<_> = (0..config.threads)
        .map(|tid| {
            let found = Arc::clone(&found);
            let total_attempts = Arc::clone(&total_attempts);
            let pattern = pattern.clone();
            let incremental = incremental.clone();
            let prefix_bytes = prefix_bytes.clone();
            let suffix_bytes = suffix_bytes.clone();

            thread::spawn(move || {
                let mut batch_start: u64 = 0;

                std::iter::from_fn(|| {
                    if should_stop(&found, &total_attempts, max_attempts) {
                        return None;
                    }
                    let range = batch_start..batch_start + batch_size;
                    batch_start += batch_size;
                    Some(range)
                })
                .find_map(|mut batch| {
                    let batch_base = batch.start;
                    let result = batch.find_map(|counter| {
                        let nonce = generate_nonce(counter, tid as u16);
                        let hash = incremental.hash_with_nonce(&nonce);
                        pattern.matches_raw(&hash, position).then(|| {
                            found.store(true, Ordering::Relaxed);
                            total_attempts.fetch_add(counter - batch_base + 1, Ordering::Relaxed);
                            (assemble_content(&prefix_bytes, &nonce, &suffix_bytes), hash)
                        })
                    });

                    if result.is_none() {
                        total_attempts.fetch_add(batch_size, Ordering::Relaxed);
                    }

                    result
                })
            })
        })
        .collect();

    let found_for_timeout = Arc::clone(&found);
    let timeout_ms = config.timeout_ms;
    let _timeout = thread::spawn(move || {
        thread::sleep(std::time::Duration::from_millis(timeout_ms));
        found_for_timeout.store(true, Ordering::Relaxed);
    });

    let attempts = &total_attempts;
    let result = handles
        .into_iter()
        .filter_map(|h| h.join().map_err(|_| "Worker thread panicked").transpose())
        .find_map(|r| r.ok());

    let total = attempts.load(Ordering::Relaxed);

    result
        .map(|(content, hash)| SearchResult {
            content,
            hash_hex: hex::encode(hash),
            total_attempts: total,
        })
        .ok_or_else(|| {
            format!(
                "No match found after {} attempts (timeout or max-attempts reached)",
                total
            )
        })
}
