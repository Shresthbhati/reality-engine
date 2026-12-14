"""COLMAP renamed FeatureExtraction/FeatureMatching options (old: SiftExtraction/SiftMatching). The backend must work with both."""

from __future__ import annotations

from reconstruction.backend.colmap_backend import translate_options, uses_legacy_option_names

_NEW_HELP = "  --FeatureExtraction.use_gpu arg (=1)\n  --SiftExtraction.estimate_affine_shape arg (=0)\n"
# what the hosted runner's COLMAP 3.12.6 documents; it REJECTS --FeatureExtraction.use_gpu ("unrecognised option")
_OLD_HELP = "  --SiftExtraction.use_gpu arg (=1)\n  --SiftExtraction.estimate_affine_shape arg (=0)\n"


def test_detects_which_spelling_the_binary_documents():
    assert uses_legacy_option_names(_OLD_HELP) is True
    assert uses_legacy_option_names(_NEW_HELP) is False
    assert uses_legacy_option_names("") is False  # unknown: current names; a true mismatch still fails with COLMAP's own error


def test_translation_renames_only_the_renamed_options_and_keeps_values():
    args = ["--database_path", "/x/db", "--SiftExtraction.estimate_affine_shape", "1", "--FeatureExtraction.use_gpu", "0",
            "--FeatureMatching.use_gpu", "0", "--FeatureMatching.num_threads", "1", "--FeatureMatching.guided_matching", "1",
            "--Mapper.random_seed", "7", "--Mapper.init_min_tri_angle", "8"]
    old = translate_options(args, legacy=True)
    assert old == ["--database_path", "/x/db", "--SiftExtraction.estimate_affine_shape", "1", "--SiftExtraction.use_gpu", "0",
                   "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", "1", "--SiftMatching.guided_matching", "1",
                   "--random_seed", "7", "--Mapper.init_min_tri_angle", "8"]
    assert translate_options(args, legacy=False) == args and translate_options(args, legacy=False) is not args
