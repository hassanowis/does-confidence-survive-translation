"""Pinned download manifest for the four added datasets (design_v1.tex "Added datasets", report Table tab:datasets).

Every file is pinned: HuggingFace and GitHub files by repository commit, OSF files by their OSF file id and version
(?revision=<n>, OSF_REVISIONS) plus the SHA256 that the OSF API reported on 2026-11-09. `download.py` verifies every byte against these values and raises
on any difference (a changed upstream file is a finding, not something to accept silently).

Verification fields:
  sha256   - SHA256 of the file bytes (HuggingFace LFS oid, or OSF API hash)
  git_sha1 - git blob id (sha1 of b"blob <size>\\0" + bytes), used for non-LFS HuggingFace/GitHub files
  size     - byte size

Licences (recorded, not accepted on anyone's behalf; see data/added/SOURCES.md):
  WorldMedQA-V : no licence stated for the data on HuggingFace (repo has no license field and no LICENSE file);
                 the code repo github.com/WorldMedQA/V is MIT. Used for non-commercial research evaluation only;
                 no items are redistributed by this study.
  JMMMU        : MIT (HuggingFace card `license: mit`).
  MMMU         : Apache-2.0 (HuggingFace card `license: apache-2.0`).
  DermaVQA     : CC BY 4.0 (LICENSE in github.com/wyim/DermaVQA and OSF 72rp3).
  WoundcareVQA : CC BY-NC 4.0 (license.txt in OSF xsj5u); non-commercial research use only.
"""

HF_WORLDMEDQA = ("WorldMedQA/V", "7d4b008bdba5c961a249cf44c9a552675d351ca5")
HF_JMMMU = ("JMMMU/JMMMU", "955e66f71aa75844e60b13015cc5c8dc1c829d5f")
HF_MMMU = ("MMMU/MMMU", "876ce5cb130f7f7e290ce4d9984357737d4db5cf")
GH_DERMAVQA = ("wyim/DermaVQA", "686a5700089cce366ba940b4e91af1d2e04ce16d")
OSF_DERMAVQA = "72rp3"
OSF_WOUNDCARE = "xsj5u"

MEDICAL_SUBJECTS = [
    "Basic_Medical_Science",
    "Clinical_Medicine",
    "Diagnostics_and_Laboratory_Medicine",
    "Pharmacy",
    "Public_Health",
]


def _hf(dataset, repo_rev, path, size, sha256=None, git_sha1=None, dest=None):
    repo, rev = repo_rev
    return {
        "dataset": dataset,
        "host": "huggingface",
        "repo": repo,
        "revision": rev,
        "path": path,
        "url": f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}",
        "size": size,
        "sha256": sha256,
        "git_sha1": git_sha1,
        "dest": dest if dest is not None else f"{dataset}/{path}",
    }


def _gh(dataset, repo_rev, path, size, git_sha1, dest=None):
    repo, rev = repo_rev
    return {
        "dataset": dataset,
        "host": "github",
        "repo": repo,
        "revision": rev,
        "path": path,
        "url": f"https://raw.githubusercontent.com/{repo}/{rev}/{path}",
        "size": size,
        "sha256": None,
        "git_sha1": git_sha1,
        "dest": dest if dest is not None else f"{dataset}/github/{path}",
    }


# OSF file version per file id, read from https://api.osf.io/v2/files/<guid>/versions/ on 2026-11-09 (the newest
# version of each file). Each file was re-downloaded from https://osf.io/download/<guid>/?revision=<n> and matched
# the pinned SHA256 (images_final.zip of DermaVQA, 1.1 GB: HTTP 206 range request, first MiB byte-identical to the
# verified local copy). An unversioned /download/<guid>/ URL always serves the newest version, so a later upload by
# the authors would break the hash check; the ?revision= URL keeps serving the pinned bytes.
OSF_REVISIONS = {
    "krj8g": 1, "y82bn": 1, "5y6pt": 1, "p8bfu": 1,
    "jquvg": 2, "t3ur5": 1, "ad7j5": 1, "d5jmp": 1, "tyj8u": 1, "pwrzs": 1, "ra5z9": 1, "9pz63": 1, "n8urp": 1,
    "g6hae": 1, "5bqw8": 1, "s6wqe": 1, "6pz72": 1,
}


def _osf(dataset, node, guid, name, size, sha256, modified, dest=None):
    if guid not in OSF_REVISIONS:
        raise ValueError(f"OSF file {guid} ({name}) has no pinned revision in OSF_REVISIONS")
    rev = OSF_REVISIONS[guid]
    return {
        "dataset": dataset,
        "host": "osf",
        "repo": f"osf.io/{node}",
        "revision": f"OSF file {guid} version {rev}, modified {modified}",
        "path": name,
        "url": f"https://osf.io/download/{guid}/?revision={rev}",
        "size": size,
        "sha256": sha256,
        "git_sha1": None,
        "dest": dest if dest is not None else f"{dataset}/osf/{name}",
    }


SOURCES = [
    # ---------------- WorldMedQA-V (HuggingFace WorldMedQA/V) ----------------
    _hf("worldmedqa_v", HF_WORLDMEDQA, "README.md", 3839, git_sha1="dc3eb559919581f1c6d777eb30e2be40ffd0ee7d"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "brazil_english_processed.tsv", 76131114,
        sha256="16370b6c2b6714437097d3c47b2c544d20bf868093c1b6bcf9a136182f1cfb12"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "brazil_local_processed.tsv", 76135092,
        sha256="8d81f2f25bdaa8b4bc403939ca8bf23ef8b06a178f69340bc78c8ebdbee7abcf"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "israel_english_processed.tsv", 55459732,
        sha256="dd30d48c6b3cd2cec9ee54c0aca32141495379cc58cecd06db8101a423c61b1f"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "israel_local_processed.tsv", 55471478,
        sha256="a2539d5010aef8122d04c3540060963703970698cbe73b562c5e5481efec612e"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "japan_english_processed.tsv", 202268696,
        sha256="590251b7b573b08deab7346e458998a9938a3c85059dbb4d0cf50d78c0937b1b"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "japan_local_processed.tsv", 202241940,
        sha256="a3b34630d7b4423d44faf86685373acd1d2e988d445dc0671e87ce6db7fc25b4"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "spain_english_processed.tsv", 70859065,
        sha256="2c3846079ad193b4371805f70b07a63d10981ace15b37184579ab11140316b12"),
    _hf("worldmedqa_v", HF_WORLDMEDQA, "spain_local_processed.tsv", 70864604,
        sha256="df69928f199f0461bfff6e9146b90a99f828acc50f98237f1e967ef4f6d4f4e5"),
    # ---------------- JMMMU medical subset (HuggingFace JMMMU/JMMMU, split test) ----------------
    _hf("jmmmu", HF_JMMMU, "README.md", 59941, git_sha1="3c68891d8a02093d9038642cf5d4698cefa4dde8",
        dest="jmmmu/JMMMU/README.md"),
    _hf("jmmmu", HF_JMMMU, "Basic_Medical_Science/test-00000-of-00001.parquet", 4206073,
        sha256="de5acde73799c626eac96f609983726ad2185c155e15225cf262c96a640638ef",
        dest="jmmmu/JMMMU/Basic_Medical_Science/test-00000-of-00001.parquet"),
    _hf("jmmmu", HF_JMMMU, "Clinical_Medicine/test-00000-of-00001.parquet", 10900204,
        sha256="c7fd7cd8f5e6a386185bf391e5bf04a2442184925ab77356b0c38a5ae12f9965",
        dest="jmmmu/JMMMU/Clinical_Medicine/test-00000-of-00001.parquet"),
    _hf("jmmmu", HF_JMMMU, "Diagnostics_and_Laboratory_Medicine/test-00000-of-00001.parquet", 37099650,
        sha256="294cdc1be84ba08bf779cd332bd2bed67bcf6ee34f07146ed5fdc59a0594619a",
        dest="jmmmu/JMMMU/Diagnostics_and_Laboratory_Medicine/test-00000-of-00001.parquet"),
    _hf("jmmmu", HF_JMMMU, "Pharmacy/test-00000-of-00001.parquet", 1657737,
        sha256="848c76e599efc70e951954914db9599a7060c901b235a00d99a73fdba9b84a7c",
        dest="jmmmu/JMMMU/Pharmacy/test-00000-of-00001.parquet"),
    _hf("jmmmu", HF_JMMMU, "Public_Health/test-00000-of-00001.parquet", 1913479,
        sha256="0afa1b77b728a6b41fb49fe0edd85828c5ae078e4f12418836b9e2e1e0e87609",
        dest="jmmmu/JMMMU/Public_Health/test-00000-of-00001.parquet"),
    # ---------------- MMMU English counterparts (HuggingFace MMMU/MMMU, split validation) ----------------
    _hf("jmmmu", HF_MMMU, "README.md", 42788, git_sha1="13c2e0d4d7d1b00fd031d85f7f0dc3cb7db81f4e",
        dest="jmmmu/MMMU/README.md"),
    _hf("jmmmu", HF_MMMU, "Basic_Medical_Science/validation-00000-of-00001.parquet", 4131430,
        sha256="577102f6f742471a947a82579df0ffa8b7bfd1b10dc2eadbf90f9ea5ff0cddd4",
        dest="jmmmu/MMMU/Basic_Medical_Science/validation-00000-of-00001.parquet"),
    _hf("jmmmu", HF_MMMU, "Clinical_Medicine/validation-00000-of-00001.parquet", 10888251,
        sha256="2c3d29a6c838e279974731ea92fa459e15107f9213970a9a4f9312c1f102bd58",
        dest="jmmmu/MMMU/Clinical_Medicine/validation-00000-of-00001.parquet"),
    _hf("jmmmu", HF_MMMU, "Diagnostics_and_Laboratory_Medicine/validation-00000-of-00001.parquet", 37089865,
        sha256="cefb7363510a05284dd8a0b12cb7cc7f20843c65d6b7101eefe3929d4061a592",
        dest="jmmmu/MMMU/Diagnostics_and_Laboratory_Medicine/validation-00000-of-00001.parquet"),
    _hf("jmmmu", HF_MMMU, "Pharmacy/validation-00000-of-00001.parquet", 1551086,
        sha256="93bc3de041d8f69b9e7cd29886ad68f26ac5b11bdf221cabb5f84b8b8d8ca6a9",
        dest="jmmmu/MMMU/Pharmacy/validation-00000-of-00001.parquet"),
    _hf("jmmmu", HF_MMMU, "Public_Health/validation-00000-of-00001.parquet", 1510182,
        sha256="c8525f7af4a47ffd3c2959816147911203782c8e1116267f4e6e54026ef0f923",
        dest="jmmmu/MMMU/Public_Health/validation-00000-of-00001.parquet"),
    # ---------------- DermaVQA iiyi (GitHub wyim/DermaVQA text; OSF 72rp3 images and newer corrections) -------
    _gh("dermavqa", GH_DERMAVQA, "README.md", 7907, "c517ac2b30018fe517c2856e7efd65316de5f0d2"),
    _gh("dermavqa", GH_DERMAVQA, "LICENSE", 18653, "a2c95fc1559c88a47f83793422c3fc20424e1f21"),
    _gh("dermavqa", GH_DERMAVQA, "data/iiyi/valid_ht.json", 277944, "42e638e9b3ccef3a5db23131a6861c419ab22b75"),
    _gh("dermavqa", GH_DERMAVQA, "data/iiyi/test_ht.json", 525355, "49752ee093777174a1b766bf0ffb7888dbd5fb6b"),
    _gh("dermavqa", GH_DERMAVQA, "data/iiyi/test_ht_spanishtestsetcorrected.json", 526834,
        "dac606953c8407f045dc5441f73d65b07b60b186"),
    _gh("dermavqa", GH_DERMAVQA, "data/iiyi/split2encounterids.json", 17179,
        "fb4621ff2ff879c0469df3af6281bf0321842c50"),
    _osf("dermavqa", OSF_DERMAVQA, "krj8g", "valid_ht_v2.json", 277943,
         "2a136ba3104896c6bdfccab97db1d9471c0fba256c2f46b88251f75be79469e6", "2025-03-03T23:36:48"),
    _osf("dermavqa", OSF_DERMAVQA, "y82bn", "test_ht_v3_spanishtestsetcorrected.json", 526831,
         "8bebbe80d998b154452c3c260be58958b8e4d00ae6e5303d125b0ee58e568573", "2025-03-03T23:36:49"),
    _osf("dermavqa", OSF_DERMAVQA, "5y6pt", "dermavqa_metadata.json", 12519,
         "e47a857bdc08883ccaaa640d805fafe32c5f5cd66243d7ce1ba25d8547b4e375", "2024-07-01T17:53:44"),
    _osf("dermavqa", OSF_DERMAVQA, "p8bfu", "images_final.zip", 1104296867,
         "b3c4a8ae2afc1bef1991a45be9b18492eedd16580312a02ecb6089c6e2fc35fa", "2024-07-01T18:12:10"),
    # ---------------- WoundcareVQA (OSF xsj5u) ----------------
    _osf("woundcarevqa", OSF_WOUNDCARE, "jquvg", "README_woundcarevqa_dataset.md", 5104,
         "eb72a0f69d105112c3fc248d06af0db95f7679105c5b45bfd55e1a7f423c20fe", "2025-09-29T23:08:49"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "t3ur5", "license.txt", 19347,
         "41003d4a74749c0220e33dd415042164b5a1093ed401f36277234f772d22d3d0", "2025-09-02T21:50:51"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "ad7j5", "data_dictionary.txt", 4301,
         "e025f04bf13ac617f01726422f7e1ab23698eea68a50a75a486919c63771015c", "2025-09-02T21:27:37"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "d5jmp", "woundcarevqa.json", 1006107,
         "71d4712e6eca0f1658f6dceadecd1260707a583cfdd8527519cf0a8740340ede", "2025-09-02T21:27:51"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "tyj8u", "woundcarevqa_metadata.xlsx", 8899,
         "87de936fa121d70bd9185df9de4aca81751cada0417b5eeecfb70adf1cf40bce", "2025-09-02T21:28:07"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "pwrzs", "images_final.zip", 68302788,
         "df926fd58e9fa7e56380098a651ceeeb8ffb194502f99985615aedbce6101d4d", "2025-09-02T21:28:49"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "ra5z9", "images_train.zip", 35751286,
         "bae810a27d4d54f0fbd0f7a13826f6bc3263e8194a394f40c875c708127eda06", "2025-09-23T20:47:42"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "9pz63", "images_valid.zip", 10810386,
         "0dc59388945866d0cbabab65a49a0213787f440a41960d378a5ec6ae142e23ab", "2025-09-23T20:23:24"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "n8urp", "images_test.zip", 21280781,
         "455f01b55eefaab916a3bb6101e012b2b9d6c5cd811d1a35ea771bd2cf44236a", "2025-09-23T20:14:19"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "g6hae", "challenge_train.json", 390215,
         "39775c76f654e63fa75bce9998382d5345e6a4df85916e345c1b21dff1d57124", "2025-09-02T21:31:32"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "5bqw8", "challenge_valid.json", 214651,
         "8a8e531cccef0903505e1f5caed7227758fc1f7725c8d0b5bdea56b8b55d4fb7", "2025-09-02T21:31:51"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "s6wqe", "challenge_test.json", 262871,
         "bac217e36cca975460cdf5c34d621bdfdccf19da1878df174d083bb0a00a0eee", "2025-09-02T21:32:27"),
    _osf("woundcarevqa", OSF_WOUNDCARE, "6pz72", "woundcarevqa-jbi-2025.pdf", 2986395,
         "fa7655bb8066bef46138ef860615ae468878d4c6b69685c2e2141e4e4ad1a9e1", "2026-02-17T05:03:34"),
]

_osf_used = {s["url"].split("/download/")[1].split("/")[0] for s in SOURCES if s["host"] == "osf"}
if set(OSF_REVISIONS) != _osf_used:
    raise ValueError(f"OSF_REVISIONS keys {sorted(set(OSF_REVISIONS) ^ _osf_used)} do not match the OSF sources")

LICENCES = {
    "worldmedqa_v": "No licence stated for the data (HuggingFace WorldMedQA/V has no license field, no LICENSE file); "
                    "code repo github.com/WorldMedQA/V is MIT. Used for non-commercial research evaluation only; "
                    "items and images are not redistributed by this study.",
    "jmmmu": "JMMMU: MIT (HuggingFace card). MMMU: Apache-2.0 (HuggingFace card).",
    "dermavqa": "CC BY 4.0 (LICENSE in github.com/wyim/DermaVQA; dermavqa_metadata.json declares CC-BY-4.0).",
    "woundcarevqa": "CC BY-NC 4.0 (license.txt in OSF xsj5u); README: 'only for scientific research purposes'. "
                    "Non-commercial research use only.",
}
