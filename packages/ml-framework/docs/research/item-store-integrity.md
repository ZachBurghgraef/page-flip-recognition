# Detecting corrupted or truncated Items in the Item Store

_Written before ADR 0005, when the Item Store was called the frame store and lived at `outputs/frame-store`; paths and timings below are as measured then._

Researched 2026-12-07 against **git v2.47.0, dvc-data 3.18.3 / dvc-objects 5.3.1, git-annex 10.20250520, restic v0.20.0, borg 1.4.5, kubo v0.43.2 (go-ds-flatfs v0.6.1), OCI image-spec v1.1.1 and containerd v2.4.3**. Source links point at those tags. Timings were measured on this machine (i7-8700K, ext4 under WSL2, Python 3.14.4, OpenSSL 3.5.5) against `outputs/frame-store` at commit `2e15979`. The scripts live outside the repo.

Scope: the owner has decided to **keep the `.jpg` extension** and the **`.partial` + rename write**. For those two, this note covers only the remaining hardening, not whether to adopt them.

## TL;DR

1. **No second hash map is needed.** In every tool studied, the stored file's name (or key) *is* its expected hash. To check a file you re-hash it and compare the result with its own name. git fsck reports a "hash-path mismatch" ([fsck.c](https://github.com/git/git/blob/v2.47.0/builtin/fsck.c#L615-L640)). restic's design doc says files can be checked "by simply running the program `sha256sum` on the file and comparing its output to the file name" ([design.rst](https://github.com/restic/restic/blob/v0.20.0/doc/design.rst#L40-L46)). The OCI layout says the content of `blobs/<alg>/<encoded>` "MUST match the digest" ([image-layout.md](https://github.com/opencontainers/image-spec/blob/v1.1.1/image-layout.md#L58-L61)). For this store you strip `.jpg` from the name and compare. The manifest's `file_hash` column already says which Items *should* exist.
2. **Most tools do not re-verify an existing object when you add it again.** git, DVC (default) and containerd all skip the write once the target path exists, which is what this repo does now. Verification happens instead (a) when a copy arrives from somewhere else (verify-on-write/transfer), (b) when some readers load data (verify-on-read), and (c) in an explicit, user-run scrub: `git fsck`, `git annex fsck`, `restic check --read-data`, `borg check --verify-data`, `ipfs repo verify`. **None of these scrubs runs automatically.**
3. **Re-hashing everything is cheap here.** A sha256 check of all 2,989 stored Items (950 MB) against their names took **2.0 s** with a warm page cache on one thread, **0.75 s** with 4 threads, and **4.9 s** on the first, partly cold run. Hashing one Item costs **0.66 ms**, against **6.7 ms** to decode it as a JPEG. A `stat` of every file took **0.01 s**.
4. **Stat-based caches** (DVC's state db keys on inode + mtime + size) only spare you re-hashing files that *you* changed through the filesystem. They cannot see bit rot or a same-size overwrite that keeps its mtime. A **size check** is the one cheap stat that catches truncation, and git-annex builds the size into every key so that `fsck --fast` can still catch it ([Fsck.hs](https://hackage.haskell.org/package/git-annex-10.20250520/src/Command/Fsck.hs)).
5. **Recommendation (opinion, section 8):** (1) write the bytes you hashed, not a second read of the source, and fsync the file and its directory; (2) on re-ingest, when the target exists, compare it with the source hash you just computed and replace it if it differs; (3) add a `verify_store()` scrub that re-hashes every file against its name, clears stray `.partial` files, and checks the store against the manifest. Run it before finalizing a Dataset Variant. (4) Make stored Items read-only. Leave stat caches, verify-on-read and fs-verity for when the data grows.

---

## 1. What the Item Store did when this was written

`_store_frame` ([source_dataset.py](../../src/page_flip_recognition/source_dataset.py), lines 39-51):

- hashes the Source Dataset file with `hashlib.sha256(path.read_bytes())`;
- targets `<root>/<sha256[:2]>/<sha256><suffix>`;
- if the target **exists**, returns at once;
- otherwise copies the source to `<target>.partial` with `shutil.copyfile`, then `partial.replace(target)`.

What this protects against, and what it doesn't (my reading of the code, not from a source):

| Failure | Caught today? |
|---|---|
| Process killed mid-copy | Yes. The final name only ever appears through the atomic rename, which `os.replace` documents as "an atomic operation (this is a POSIX requirement)" ([os.rst](https://github.com/python/cpython/blob/v3.14.0/Doc/library/os.rst?plain=1#L2799-L2805)). A `.partial` file is left behind. |
| Power loss / kernel crash shortly after the copy | Not guaranteed. There is no fsync (section 6.2). |
| Source file changes between the hash read and the copy read | **No.** The bytes hashed and the bytes copied come from two separate reads, and the copy is never hashed. |
| Stored file later truncated, overwritten or bit-rotted | **No.** Re-ingest checks only `target.exists()`. |
| Stray `.partial` files from earlier crashes | **No.** Nothing removes them. (There are none in `outputs/frame-store` today.) |
| Two ingests running at once | Both write the same fixed `<name>.partial`, so their writes can interleave. Since both write identical bytes this is probably harmless, but it is not designed for. |

Stored files are mode `-rw-r--r--` (checked with `stat`), so nothing stops an accidental in-place edit.

## 2. Verify-on-write, verify-on-read, and periodic scrub

Three places a store can check content against its hash:

- **Verify-on-write:** hash the bytes as they arrive and refuse to publish them under a name they don't match.
- **Verify-on-read:** re-hash when data is read back for use.
- **Scrub / fsck:** walk the store on demand and re-hash everything.

| Tool | Verify-on-write | Re-verify an existing object on re-add | Verify-on-read | Scrub (default depth) |
|---|---|---|---|---|
| **git** | Hashes while writing the loose object; if the target already exists and the link path is used, it byte-compares the new temp file with the existing one ([check_collision](https://github.com/git/git/blob/v2.47.0/object-file.c#L1977-L2025), [finalize_object_file_flags](https://github.com/git/git/blob/v2.47.0/object-file.c#L2036-L2080)). | No. `write_object_file` stops as soon as `freshen_packed_object() \|\| freshen_loose_object()` reports the object exists ([object-file.c](https://github.com/git/git/blob/v2.47.0/object-file.c#L2434-L2437)), and freshen is an existence check plus an mtime touch ([check_and_freshen](https://github.com/git/git/blob/v2.47.0/object-file.c#L1076)). | `parse_object` re-hashes unless the caller passes `PARSE_OBJECT_SKIP_HASH_CHECK` ([object.c](https://github.com/git/git/blob/v2.47.0/object.c#L299-L345)). I did not check which read paths skip it. Incoming objects from fetch/push are fsck'd only if `transfer.fsckObjects` is set; it "Defaults to false" ([transfer.txt](https://github.com/git/git/blob/v2.47.0/Documentation/config/transfer.txt#L39-L42)). | `git fsck` "tests SHA-1 and general object sanity" and reports "hash mismatch" ([git-fsck](https://git-scm.com/docs/git-fsck)). Manual. `--connectivity-only` skips blobs: "Corruption in blob objects will not be detected at all." |
| **DVC** (local cache) | Only with `verify` on. `HashFileDB.DEFAULT_VERIFY = False`; with verify on, `add` hashes the object before and after the transfer ([db/\_\_init\_\_.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/__init__.py#L51-L127)). The remote `verify` option makes `pull`/`fetch` "recalculate file hashes", is on by default only for Google Drive, and "may slow down the operations" ([remote modify](https://doc.dvc.org/command-reference/remote/modify)). | No by default: `ObjectDB.add` skips any oid for which `fs.isfile(path)` is true ([dvc-objects db.py](https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/db.py#L85-L86), [L159-L164](https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/db.py#L159-L164)). | `LocalHashFileDB.check` **trusts any file whose mode is 0o444 without hashing it**; otherwise it hashes (through the state cache, section 5) and *deletes* the file on mismatch ([local.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/local.py#L124-L131), [db/\_\_init\_\_.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/__init__.py#L141-L180)). | I found no standalone cache-fsck command in the DVC docs I read. |
| **git-annex** | Yes for downloads: "By default, git-annex will verify the checksums of objects downloaded from remotes" (`annex.verify`) ([git-annex](https://git-annex.branchable.com/git-annex/)). | Not confirmed from a primary source. | Not confirmed. | `git annex fsck` checks the key's size, then its checksum, and **moves bad content aside** ("Bad content is moved aside", to `gitAnnexBadDir`) ([Fsck.hs](https://hackage.haskell.org/package/git-annex-10.20250520/src/Command/Fsck.hs)). `--fast` "Avoids expensive checksum calculations" but keeps the size check. `--incremental` with checkpoints "every 1000 files or every 5 minutes" ([git-annex-fsck](https://git-annex.branchable.com/git-annex-fsck/)). Manual. |
| **restic** | Yes. Before upload, each encrypted blob is decrypted again and re-hashed, to catch "hardware issues or software bugs" ([repository.go](https://github.com/restic/restic/blob/v0.20.0/internal/repository/repository.go#L409-L449)); `NoExtraVerify` turns it off ([L64-L68](https://github.com/restic/restic/blob/v0.20.0/internal/repository/repository.go#L64-L68)). The local backend also checks the written byte count ([local.go](https://github.com/restic/restic/blob/v0.20.0/internal/backend/local/local.go#L164-L167)). | Not applicable: content goes into new pack files. | Yes: blobs loaded from a pack fail with an error "if decryption failed or the blob hash does not match" ([repository.go](https://github.com/restic/restic/blob/v0.20.0/internal/repository/repository.go#L1071-L1075)). | `restic check` by default "does not verify that the actual pack files on disk in the repository are unmodified". `--read-data` re-hashes every pack against its name ([checker.go](https://github.com/restic/restic/blob/v0.20.0/internal/repository/checker.go#L402-L471)); `--read-data-subset=n/t` or `x%` checks a slice per run ([docs](https://github.com/restic/restic/blob/v0.20.0/doc/045_working_with_repos.rst#L482-L525)). Manual; the docs say only to run it "regularly". |
| **borg** | Not confirmed. | Not applicable (segment log). | Not confirmed. | `borg check` reads segments and checks them "by size and CRC"; `--verify-data` is "a complete cryptographic verification and hence very time consuming" ([check.rst.inc](https://github.com/borgbackup/borg/blob/1.4.5/docs/usage/check.rst.inc#L93-L139)). Borg stores chunks inside ~500 MB segment files with a CRC32 per entry ([data structures](https://borgbackup.readthedocs.io/en/1.4.5/internals/data-structures.html)), so the "file name = hash" idea doesn't apply to its files. |
| **IPFS (kubo)** | Not confirmed. | Not confirmed. | Only if `Datastore.HashOnRead` is true: "all block reads from the disk will be hashed and verified. This will cause increased CPU utilization. Default: `false`" ([config.md](https://github.com/ipfs/kubo/blob/v0.43.2/docs/config.md#datastorehashonread)). | `ipfs repo verify`: "Each block is read and validated against its CID". Read-only by default; `--drop` removes corrupt blocks and `--heal` re-fetches them ([repo.go](https://github.com/ipfs/kubo/blob/v0.43.2/core/commands/repo.go#L370-L395)). Manual. |
| **OCI / containerd** | Spec: "Before consuming content ... from untrusted sources, the byte content SHOULD be verified against the digest string", and size SHOULD be checked first ([descriptor.md](https://github.com/opencontainers/image-spec/blob/v1.1.1/descriptor.md#L105-L108)). containerd's `Commit` checks the size, then the digest, before the rename ([writer.go](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/writer.go#L111-L136)). | No: if the target exists, `Commit` discards the new ingest and returns `ErrAlreadyExists` ([writer.go](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/writer.go#L148-L154)). | `ReaderAt` just opens the file ([store.go](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/store.go#L146-L158)). Where the filesystem supports it, containerd turns on **fs-verity**, so the kernel verifies every read ([writer.go](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/writer.go#L163-L169)). | Not confirmed from a primary source. |

Pattern across the tools: **verify when bytes cross a trust boundary** (network, another disk, a user-supplied file), **trust what is already in place**, and **leave re-checking at rest to a scrub the user runs**. git-annex and kubo go further: a scrub can repair, by quarantining or re-fetching the bad copy.

## 3. Do you need a separate hash index?

**No, not to detect corruption.** The name is the expected checksum, so each file carries its own expected value:

- restic: the file name "is the lower case hexadecimal representation of the storage ID, which is the SHA-256 hash of the file's contents. This allows for easy verification of files for accidental modifications, like disk read errors, by simply running the program `sha256sum` on the file and comparing its output to the file name" ([design.rst](https://github.com/restic/restic/blob/v0.20.0/doc/design.rst#L40-L46)). `check --read-data` does exactly that per pack: "pack ID does not match" ([checker.go](https://github.com/restic/restic/blob/v0.20.0/internal/repository/checker.go#L469-L471)).
- git: `fsck_loose` gets the expected oid from the path, re-hashes the object, and reports `hash-path mismatch` ([fsck.c](https://github.com/git/git/blob/v2.47.0/builtin/fsck.c#L615-L640), [object-file.c](https://github.com/git/git/blob/v2.47.0/object-file.c#L3064-L3071)). git hashes a header plus the content, so `sha256sum` on a loose object does not give its name. That detail doesn't apply here.
- DVC: `check(oid)` hashes the file at `oid_to_path(oid)` and compares it with `oid` ([db/\_\_init\_\_.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/__init__.py#L141-L180)).
- OCI: blobs are "named by their contents", and the spec's example runs `shasum -a 256` on a blob to show it matches its name ([image-layout.md](https://github.com/opencontainers/image-spec/blob/v1.1.1/image-layout.md#L51-L61)).
- kubo: `ipfs repo verify` validates each block "against its CID" ([repo.go](https://github.com/ipfs/kubo/blob/v0.43.2/core/commands/repo.go#L370-L376)).

For this store, the check is `sha256(file) == file.name.removesuffix(".jpg")`. I ran it on all 2,989 files and got 0 mismatches.

What the name alone does **not** give you (my reasoning):

- **Missing files.** A deleted file leaves nothing to re-hash. You find it by comparing the store with the **manifest**, which already lists every `file_hash` a Dataset Variant needs. This is the job git does with refs and connectivity, and restic with its index and snapshots. The manifest is that index; it does not need to store hashes a second time.
- **A cheap truncation check without hashing.** The name holds no size. git-annex keys carry the size (e.g. `SHA256E-s744506832--...`, [backends](https://git-annex.branchable.com/backends/)), so `checkKeySize` can flag "Bad file size" from a `stat` alone ([Fsck.hs](https://hackage.haskell.org/package/git-annex-10.20250520/src/Command/Fsck.hs)). OCI descriptors carry `size` for the same reason. If you want that here, a `file_size` column in the manifest is the natural place. Since full re-hashing takes about 2 s (section 4), it is optional now.
- **Protection against malice.** Someone who can rewrite a file can also rename it to the new hash. Then it is internally consistent, but no longer the Item the manifest refers to. The manifest check (is every `file_hash` present and correct?) catches that case too, because the manifest names the original hash.

## 4. Cost of re-hashing: measured

Scripts: `bench_rehash.py`, `bench_parallel.py` and `bench_decode.py` in `/home/zb/.claude/jobs/6a78ab30/tmp/` (not in the repo). They open the store read-only and use `hashlib.file_digest(f, "sha256")`.

| Measurement | Result |
|---|---|
| Files / bytes | 2,989 files, 949,956,558 bytes (~318 KB per Item) |
| Full sha256 check vs. names, 1 thread, first run (partly cold cache) | 4.93 s |
| Same, warm page cache (runs 2 and 3) | 2.00 s, 1.98 s (≈ 475 MB/s) |
| Same, thread pool of 4 / 8 | 0.75 s / 1.24 s |
| Read all bytes without hashing (warm) | 0.10 s |
| `stat` every file | 0.01 s |
| In-memory sha256 throughput | 485 MiB/s (CPU has no SHA-NI extension) |
| sha256 of one Item vs. JPEG decode of one Item (Pillow 13.0.0, 300-Item sample) | 0.66 ms vs. 6.72 ms |

Notes:

- Hashing is **CPU-bound** here: warm throughput matches the in-memory sha256 rate, and a plain read is 20 times faster. `hashlib` releases the GIL on large inputs, so threads help. I can't explain why 8 threads were slower than 4 on this WSL machine; I did not investigate.
- I could not drop the page cache (no root), so **true cold-disk time is not measured**. The 4.9 s first run is an upper estimate for a partly warm cache, not a cold read.
- Extrapolation (arithmetic, not measured): 1 million Items of this size is about 318 GB, about 11 minutes of single-core hashing at 475 MB/s. Disk reads would then likely dominate. That is where incremental or subset scrubs (restic `--read-data-subset`, git-annex `--incremental`) start to matter.
- Verify-on-read inside a training data loader would add about 10% to the per-Item decode cost (0.66 ms on top of 6.72 ms), before any augmentation.

## 5. Stat-based caches: what they catch and what they miss

**DVC's state db.** The site cache dir "contains a SQLite state database that stores hash values for files", with "timestamps and inodes to avoid unnecessary file hash computations" ([internal files](https://doc.dvc.org/user-guide/project-structure/internal-files)). In the code, the cache key is `tokenize([ino, mtime, size])`. A stored hash is reused only if that key still matches ([state.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/state.py#L122-L123), [L229-L250](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/state.py#L229-L250)). On top of that, the local cache treats mode `0o444` as "already verified" and skips hashing entirely (section 2).

**git-annex WORM backend** goes further and *uses* stat data as the identity: it "assumes that any file with the same filename, size, and modification time has the same content" ([backends](https://git-annex.branchable.com/backends/)).

What these catch, and what they miss (reasoning from how `st_mtime` works):

- mtime "is changed by file modifications, for example, by mknod(2), truncate(2), utime(2), and write(2)" ([inode(7)](https://man7.org/linux/man-pages/man7/inode.7.html)). So a stat cache notices **changes made through the filesystem API**: an edit, a truncation, a replacement under a new inode.
- **Bit rot or a bad sector** changes the bytes without any write call, so inode, mtime and size all stay the same. A stat cache will happily return the old, now wrong hash. Only re-reading the bytes catches it. That is why restic, borg and git-annex make full-content checks opt-in, separate commands.
- mtime can be set explicitly. `utime(2)` is listed above, and copy tools often preserve mtime. A same-size overwrite with the mtime restored is invisible to the cache.
- **Size alone catches truncation**, the failure most likely from an interrupted copy outside the temp+rename path. It costs one `stat`.

Opinion: a stat cache is a speed tool for "has this workspace file changed since I last hashed it?". It is not an integrity check. At 3k Items and about 2 s per full check it adds state to keep correct and saves almost nothing.

## 6. Hardening the write path

### 6.1 Read-only objects

| Tool | Mode of stored objects |
|---|---|
| git | Loose objects are created through `git_mkstemp_mode(..., 0444)` ([create_tmpfile](https://github.com/git/git/blob/v2.47.0/object-file.c#L2140-L2168)) |
| DVC | `CACHE_MODE = 0o444`, set by `protect()` after `add`. Failure is "not fatal" on "funky filesystems" ([local.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/local.py#L24), [L115-L122](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/local.py#L115-L122)). The docs explain why: linked workspace files are read-only "in order to protect the cache from corruption" ([large dataset optimization](https://doc.dvc.org/user-guide/data-management/large-dataset-optimization)) |
| git-annex | Write bits are removed from the object **and its directory**, so that following a symlink and deleting the file also fails. Limitation: an explicit `chmod +w` defeats it, and true immutability usually needs root ([lockdown](https://git-annex.branchable.com/internals/lockdown/), [internals](https://git-annex.branchable.com/internals/)) |
| restic | `setFileReadonly` after the rename, "to avoid accidental modifications" ([local.go](https://github.com/restic/restic/blob/v0.20.0/internal/backend/local/local.go#L192-L198)) |
| containerd | `chmod` with `&^0333` after commit: "provides _some_ protection" ([writer.go](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/writer.go#L188-L202)) |

Pros: cheap, and it stops accidental in-place edits by tools and scripts (e.g. an image editor saving over an Item). Cons: it doesn't stop root, `chmod`, or media errors. Deleting the store needs `chmod -R u+w` first if the directories are locked too, as git-annex notes. DVC also uses the mode as a "verified" flag, which only makes sense if nothing else ever sets 0444.

The kernel-enforced version is **fs-verity**: once enabled, a file is read-only and "all reads from the file are automatically verified against the file's Merkle tree", on ext4, f2fs and btrfs ([fsverity](https://docs.kernel.org/filesystems/fsverity.html)). containerd enables it when available. Not confirmed: whether WSL2's kernel and this ext4 volume have the verity feature enabled. I did not test it.

### 6.2 Temp file + rename, and fsync (already chosen; remaining gaps)

Every tool studied writes to a temp name and renames:

- git creates the temp file in the **same directory** as the final name "to avoid cross-directory filename renames, because those can have problems on various filesystems (FAT, NFS, Coda)" ([object-file.c](https://github.com/git/git/blob/v2.47.0/object-file.c#L2133-L2168)).
- DVC uses a random `.<token>.tmp` in the target directory, then `os.replace` ([local.py](https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/fs/local.py#L87-L92), [tmp_fname](https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/fs/utils.py#L182-L184)).
- restic writes `<final>-tmp-<random>`, preallocates, checks the byte count, `f.Sync()`, closes, renames, **fsyncs the directory**, then sets read-only ([local.go](https://github.com/restic/restic/blob/v0.20.0/internal/backend/local/local.go#L120-L198)). This is the most complete local example in this set.
- containerd: `fp.Sync()`, size and digest check, rename, `syncDir` ([writer.go](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/writer.go#L97-L161)).

Rename makes the switch atomic for other processes. rename(2) promises "no point at which another process attempting to access newpath will find it missing" ([rename(2)](https://man7.org/linux/man-pages/man2/rename.2.html)). **It says nothing about crashes.** Crash durability needs fsync:

- "Calling fsync() does not necessarily ensure that the entry in the directory containing the file has also reached disk. For that an explicit fsync() on a file descriptor for the directory is also needed" ([fsync(2)](https://man7.org/linux/man-pages/man2/fsync.2.html)).
- On ext4 with the default `auto_da_alloc`, the filesystem detects "the replace-via-rename and replace-via-truncate patterns" and forces the data out before the rename commits, which avoids zero-length files after a crash ([ext4 admin guide](https://docs.kernel.org/admin-guide/ext4.html)). This store is on ext4, so today's code is probably safe in practice. That is a property of one filesystem, though, not a guarantee the code makes.
- git does **not** fsync loose objects by default: the platform default "is equivalent to `core.fsync=committed,-loose-object`, which has good performance, but risks losing recent work in the event of an unclean system shutdown" ([core.txt](https://github.com/git/git/blob/v2.47.0/Documentation/config/core.txt#L612-L677), [write-or-die.h](https://github.com/git/git/blob/v2.47.0/write-or-die.h#L32-L34)). Its `batch` mode amortises the cost over many files by issuing writeout-only flushes, then "a single full fsync of a dummy file".
- In dvc-objects 5.3.1, `put_file` copies and calls `os.replace` with no fsync, and I found no fsync in that module or in `fs/utils.py`.

Remaining gaps in this repo, given the existing `.partial` + rename:

1. **No fsync of the `.partial` file before the rename**, and **no fsync of the shard directory after it**. Cost: one `os.fsync` per Item, plus one per directory. That is cheap for 3k files, unmeasured here. A batch variant (fsync the files, then each touched directory once at the end) follows git's batch idea.
2. **Stray `.partial` files are never cleaned up.** restic avoids reuse by embedding the final name plus a random suffix. flatfs wipes its `.temp` directory when it opens ([flatfs.go](https://github.com/ipfs/go-ds-flatfs/blob/v0.6.1/flatfs.go#L277-L295)). Here, either delete `*.partial` at the start of an ingest, or have the scrub delete them. Any `.partial` is by definition unpublished, so deleting it is always safe while no ingest is running.
3. **The fixed `.partial` name** collides if two ingests run at once. `tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix=".partial")` keeps the recognisable suffix but makes the name unique.
4. **The bytes published are not the bytes hashed** (section 1). Writing the `read_bytes()` buffer you already hashed into the `.partial` file closes that gap for free.

## 7. Layout: `sha256[:2]` sharding and the `.jpg` extension

### 7.1 Sharding

- git spreads loose objects "over 256 subdirectories using the first two characters of the sha1 object name to keep the number of directory entries in `objects` itself to a manageable number" ([gitrepository-layout](https://git-scm.com/docs/gitrepository-layout)). git also packs loose objects once there are "approximately more than" `gc.auto` = 6700 of them ([gc.txt](https://github.com/git/git/blob/v2.47.0/Documentation/config/gc.txt#L19-L24)), so its loose fan-out never gets very large.
- DVC: `<cache>/files/md5/<2 chars>/<rest>` ([internal files](https://doc.dvc.org/user-guide/project-structure/internal-files), [oid_to_path](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/local.py#L47-L51)).
- restic: `data/<2 hex>/<id>` (example layout in [design.rst](https://github.com/restic/restic/blob/v0.20.0/doc/design.rst)).
- git-annex: **two** levels of three hex characters, taken from the md5 of the key, "to avoid issues with too many files in one directory" ([hashing](https://git-annex.branchable.com/internals/hashing/)). The two levels also let it remove the write bit from each object's own directory ([internals](https://git-annex.branchable.com/internals/)).
- kubo flatfs: `next-to-last/2`, i.e. the two characters before the last one ([shard.go](https://github.com/ipfs/go-ds-flatfs/blob/v0.6.1/shard.go#L60-L74), [config.md](https://github.com/ipfs/kubo/blob/v0.43.2/docs/config.md)). The layout "is fixed when the repo is created" and can't be changed in place. I found no primary source giving the reason for next-to-last rather than a prefix.
- OCI layout and containerd: **no sharding**, `blobs/sha256/<hex>` ([image-layout.md](https://github.com/opencontainers/image-spec/blob/v1.1.1/image-layout.md#L44-L61), [blobPath](https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/store.go#L646-L652)).

At this scale (arithmetic): 2,989 files over 256 shards is about 12 per directory; 1M files is about 3.9k per shard; 100M is about 390k. ext4 indexes large directories with a hash tree that works "basically the same as ... a B-Tree keyed by the hash value" ([ext4 directories](https://docs.kernel.org/filesystems/ext4/directory.html)), so even one flat directory would be fine at 3k. Opinion: the one-level shard costs nothing, matches git/DVC/restic, and helps tools that list or sync directories (`ls`, Windows Explorer over `\\wsl$`, cloud sync, `rsync`). Keep it. Revisit (a second level, as in git-annex) only around tens of millions of Items. Changing it later means moving every file, as kubo warns.

### 7.2 Keeping `.jpg` (decided): implications for verification

git-annex's **default** backend, SHA256E, does the same thing: it "combines a 256 bit SHA-2 hash of the file's content with the file's extension". The plain SHA256 backend "can lead to better deduplication but can confuse some programs" ([backends](https://git-annex.branchable.com/backends/)). kubo's flatfs also adds a fixed `.data` extension ([flatfs.go](https://github.com/ipfs/go-ds-flatfs/blob/v0.6.1/flatfs.go#L42)). git, DVC, restic and OCI use the bare hash.

Consequences to handle in code (my reasoning, given the decision):

- The verifier must compare the hash with `name.removesuffix(suffix)` (DVC does the same thing with `.split(".")[0]`, [db/\_\_init\_\_.py](https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/__init__.py#L174-L180)). It should also flag files whose stem isn't 64 hex characters, such as stray `.partial` files.
- The manifest stores only `file_hash`, so code that loads an Item from a manifest row must know the suffix. Today it is always `.jpg`, because ingest globs `*.jpg`. A single helper such as `item_path(store_root, file_hash)` keeps that assumption in one place.
- Duplicate content under different suffixes (`.jpg` / `.JPG` / `.jpeg`) would be stored once per suffix. The owner accepts this. The scrub should then expect that one hash can appear under more than one name.

## 8. Recommendations for this repo (opinion)

Ranked by value per effort for now (small, static Source Dataset), with notes on what changes once data keeps arriving.

1. **Make the write self-verifying and durable.** Write the buffer you hashed into a uniquely named `.partial` in the shard directory, `flush` + `os.fsync`, `os.replace`, fsync the directory, then `chmod 0o444`. This is restic's sequence. It closes the "two reads" gap and the crash gap. Cost: a few lines and a negligible runtime cost at this scale.
2. **Re-verify on re-ingest instead of trusting `exists()`.** Ingest already reads and hashes every source Item. Re-hashing the stored copy too adds about one more read+hash per Item (≈2 s for the whole set, section 4). On mismatch, quarantine the bad file (move it to `<root>/bad/`, as git-annex does; the Item Store uses `<root>/quarantine/` instead, see #23) and write a fresh copy from the source. This makes "ingest twice" both idempotent *and* self-repairing. With continual data, this can drop to a size check (stat) for existing files, plus the scheduled scrub below.
3. **Add a `verify_store(store_root, manifest=None)` scrub.** For every file: re-hash and compare with its name (without the suffix). Report and quarantine mismatches. Delete stray `.partial` files. If a manifest is given, report `file_hash` values with no file (missing) and, optionally, files no manifest uses (orphans). Run it **before finalizing a Dataset Variant** and before a Study. Make it exit non-zero on problems so CI can gate on it. With continual data, add a resumable subset mode (restic's `--read-data-subset`, git-annex's `--incremental`) so each run covers part of the store.
4. **Read-only Items** (`0o444`), possibly with read-only shard directories too. Cheap protection against accidental edits. The downside is having to `chmod` before cleaning up.
5. **Optional: a `file_size` column in the manifest**, for a stat-only `--fast` check of truncation (git-annex keys, OCI descriptors). It changes the manifest hash, so the test that pins the fixture's manifest hash would need updating, and every existing variant's identity would change. Only worth it once full scrubs get slow.
6. **Later, if ever: verify-on-read in the data loader** (about 10% of decode cost per Item), **fs-verity** on the store volume, or **moving to DVC** (ADR 0001 already lists it as a later swap). Skip stat caches unless scrubs take minutes; even then they save re-hashing but give no integrity guarantee (section 5).

| Option | Cost here | Catches | Misses / downsides |
|---|---|---|---|
| Today: skip if path exists | 0 | Nothing after the first write | Truncation, bit rot, edits, source-changed-mid-copy; stray `.partial` files pile up |
| (1) Write hashed buffer + fsync file and dir + unique temp name | ~5 lines; one fsync per Item (small, unmeasured) | Source changing mid-copy; power loss leaving a short/empty file; concurrent-ingest collisions | Corruption after the write |
| (2) Re-hash existing target on re-ingest, repair from source | ≈2 s per full ingest (measured) | Anything wrong with an Item that is still in the Source Dataset, and repairs it | Only runs when you ingest; can't repair Items whose source is gone |
| (3) `verify_store` scrub + manifest check + `.partial` cleanup | ≈2 s warm / ≈5 s partly cold for 3k Items; ~11 CPU-min per 1M Items (extrapolated) | Bit rot, truncation, edits, missing Items, orphans, stray temps | Detects only; repair needs a source or a second copy; must actually be run (a CI step or pre-finalize hook) |
| (4) Read-only mode `0o444` | ~1 line | Prevents accidental in-place writes | Not media errors or root; `chmod` needed to delete |
| (5) `file_size` in manifest, stat-only check | Schema change + test update | Truncation and size changes, in ~0.01 s | Same-size corruption; changes every manifest hash |
| (6a) Verify-on-read in the loader | ~0.66 ms per Item (~10% of decode) | Corruption at the moment of use, so no silent bad training data | Ongoing CPU cost every epoch; fails mid-training instead of before |
| (6b) Stat cache (DVC-style inode/mtime/size → hash) | A db to maintain | Skips re-hashing unchanged files | Bit rot and mtime-preserving overwrites (section 5); only a speed tool |
| (6c) fs-verity | Kernel/fs support; not tested on WSL2 | Every read verified by the kernel | Linux-only, needs ext4/f2fs/btrfs with verity enabled; files become immutable |

Suggested order: (1) + (2) + (3) together form one small change and make the store both idempotent and checkable without any extra index. (4) is a one-liner that can go in with them. Leave (5) and (6) until data arrives continuously.

---

## Sources

git (v2.47.0)
- https://git-scm.com/docs/git-fsck
- https://git-scm.com/docs/gitrepository-layout
- https://github.com/git/git/blob/v2.47.0/object-file.c
- https://github.com/git/git/blob/v2.47.0/builtin/fsck.c
- https://github.com/git/git/blob/v2.47.0/object.c
- https://github.com/git/git/blob/v2.47.0/write-or-die.h
- https://github.com/git/git/blob/v2.47.0/Documentation/config/core.txt
- https://github.com/git/git/blob/v2.47.0/Documentation/config/transfer.txt
- https://github.com/git/git/blob/v2.47.0/Documentation/config/gc.txt

DVC (dvc-data 3.18.3, dvc-objects 5.3.1)
- https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/__init__.py
- https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/db/local.py
- https://github.com/treeverse/dvc-data/blob/3.18.3/src/dvc_data/hashfile/state.py
- https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/db.py
- https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/fs/local.py
- https://github.com/treeverse/dvc-objects/blob/5.3.1/src/dvc_objects/fs/utils.py
- https://doc.dvc.org/command-reference/remote/modify
- https://doc.dvc.org/user-guide/project-structure/internal-files
- https://doc.dvc.org/user-guide/data-management/large-dataset-optimization

git-annex
- https://git-annex.branchable.com/git-annex-fsck/
- https://git-annex.branchable.com/git-annex/
- https://git-annex.branchable.com/backends/
- https://git-annex.branchable.com/internals/
- https://git-annex.branchable.com/internals/hashing/
- https://git-annex.branchable.com/internals/lockdown/
- https://hackage.haskell.org/package/git-annex-10.20250520/src/Command/Fsck.hs

restic (v0.20.0)
- https://github.com/restic/restic/blob/v0.20.0/doc/design.rst
- https://github.com/restic/restic/blob/v0.20.0/doc/045_working_with_repos.rst
- https://github.com/restic/restic/blob/v0.20.0/internal/backend/local/local.go
- https://github.com/restic/restic/blob/v0.20.0/internal/repository/repository.go
- https://github.com/restic/restic/blob/v0.20.0/internal/repository/checker.go

borg (1.4.5)
- https://github.com/borgbackup/borg/blob/1.4.5/docs/usage/check.rst.inc
- https://borgbackup.readthedocs.io/en/1.4.5/internals/data-structures.html

IPFS (kubo v0.43.2, go-ds-flatfs v0.6.1)
- https://github.com/ipfs/kubo/blob/v0.43.2/docs/config.md
- https://github.com/ipfs/kubo/blob/v0.43.2/core/commands/repo.go
- https://github.com/ipfs/go-ds-flatfs/blob/v0.6.1/shard.go
- https://github.com/ipfs/go-ds-flatfs/blob/v0.6.1/flatfs.go

OCI / containerd
- https://github.com/opencontainers/image-spec/blob/v1.1.1/descriptor.md
- https://github.com/opencontainers/image-spec/blob/v1.1.1/image-layout.md
- https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/writer.go
- https://github.com/containerd/containerd/blob/v2.4.3/plugins/content/local/store.go

Linux and Python
- https://man7.org/linux/man-pages/man2/fsync.2.html
- https://man7.org/linux/man-pages/man2/rename.2.html
- https://man7.org/linux/man-pages/man7/inode.7.html
- https://docs.kernel.org/admin-guide/ext4.html
- https://docs.kernel.org/filesystems/ext4/directory.html
- https://docs.kernel.org/filesystems/fsverity.html
- https://github.com/python/cpython/blob/v3.14.0/Doc/library/os.rst
