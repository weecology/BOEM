import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from deepforest.utilities import read_file

from src.active_learning import (
    draw_test_frames,
    mark_test_uploaded,
    pending_test_uploads,
    format_ensemble_suggestion_line,
    generate_pool_predictions,
    get_leaf_labels_for_taxonomy_aliases,
    row_crop_hcast_disagrees,
    select_images,
)


@pytest.fixture
def detection_model(comet_logger):
    """Duck-typed stand-in for a detection model (avoids deepforest ctor API churn)."""

    class MockDetectionModel:
        def __init__(self):
            self.comet_logger = comet_logger
            self.config = {"batch_size": 1, "workers": 0}

        def predict_tile(
            self,
            raster_paths,
            patch_size=450,
            patch_overlap=0,
            crop_model=None,
            **kwargs,
        ):
            if not isinstance(raster_paths, list):
                raster_paths = [raster_paths]

            frames = []
            for raster_path in raster_paths:
                if "empty" in raster_path:
                    continue
                num_predictions = np.random.randint(1, 4)
                df = pd.DataFrame(
                    {
                        "xmin": np.random.randint(0, 800, num_predictions),
                        "ymin": np.random.randint(0, 600, num_predictions),
                        "xmax": np.random.randint(800, 1000, num_predictions),
                        "ymax": np.random.randint(600, 800, num_predictions),
                        "label": ["Object"] * num_predictions,
                        "cropmodel_label": [0] * num_predictions,
                        "score": np.random.uniform(0.1, 0.99, num_predictions),
                        "image_path": [os.path.basename(raster_path)] * num_predictions,
                    }
                )
                frames.append(read_file(df, root_dir=os.path.dirname(raster_path)))
            if len(frames) == 0:
                return None
            return pd.concat(frames, ignore_index=True)

    return MockDetectionModel()


def test_generate_train_image_pool(detection_model):
    pool = [os.path.join("tests/data", f) for f in os.listdir("tests/data") if f.lower().endswith(".jpg")]
    train_image_pool = generate_pool_predictions(
        pool=pool,
        model=detection_model,
        patch_size=450,
        patch_overlap=0,
        min_score=0,
    )
    assert len(train_image_pool) > 0


def test_select_train_images(detection_model):
    pool = [os.path.join("tests/data", f) for f in os.listdir("tests/data") if f.lower().endswith(".jpg")]
    train_image_pool = generate_pool_predictions(
        pool=pool,
        patch_size=450,
        model=detection_model,
        patch_overlap=0,
        min_score=0,
    )
    chosen_images, _, _stats = select_images(
        preannotations=train_image_pool,
        strategy="random",
        n=1,
    )
    assert len(chosen_images) > 0


def test_get_leaf_labels_for_taxonomy_aliases():
    """Taxonomy expansion: Aves -> bird species, Cepphus -> its guillemots."""
    repo_root = Path(__file__).resolve().parent.parent
    path = repo_root / "transformed_taxonomy.json"
    if not path.exists():
        pytest.skip("transformed_taxonomy.json not found")
    aves = get_leaf_labels_for_taxonomy_aliases(path, ["Aves"])
    assert len(aves) > 1
    cepphus = get_leaf_labels_for_taxonomy_aliases(path, ["Cepphus"])
    assert cepphus == {"Cepphus grylle", "Cepphus columba"}
    combined = get_leaf_labels_for_taxonomy_aliases(path, ["Aves", "Cepphus"])
    assert "Cepphus grylle" in combined
    assert len(combined) >= len(aves)


def test_select_images_taxonomy_strategy():
    """Taxonomy strategy expands aliases to leaf labels and selects images with those labels."""
    repo_root = Path(__file__).resolve().parent.parent
    path = repo_root / "transformed_taxonomy.json"
    if not path.exists():
        pytest.skip("transformed_taxonomy.json not found")
    preannotations = pd.DataFrame(
        {
            "image_path": ["img1.jpg", "img1.jpg", "img2.jpg"],
            "cropmodel_label": ["Cepphus grylle", "Actitis macularius", "Object"],
            "score": [0.9, 0.8, 0.7],
        }
    )
    chosen_images, _chosen_pre, stats = select_images(
        preannotations=preannotations,
        strategy="taxonomy",
        n=5,
        taxonomy_path=path,
        taxonomy_aliases=["Cepphus"],
    )
    assert len(chosen_images) >= 1
    assert "img1.jpg" in chosen_images
    assert "img2.jpg" not in chosen_images
    assert stats.get("al_target_crop_hits_rows") == 1


def test_select_images_target_labels_validates_against_crop_model():
    """Target-labels strategy raises when a label is not in the crop model (typo check)."""
    preannotations = pd.DataFrame(
        {
            "image_path": ["img1.jpg"],
            "cropmodel_label": ["Cepphus grylle"],
            "score": [0.9],
        }
    )
    valid = {"Cepphus grylle", "Actitis macularius"}

    chosen_images, _, _ = select_images(
        preannotations=preannotations,
        strategy="target-labels",
        n=5,
        target_labels=["Cepphus grylle"],
        valid_labels=valid,
    )
    assert "img1.jpg" in chosen_images

    with pytest.raises(ValueError, match="not in crop model label dict"):
        select_images(
            preannotations=preannotations,
            strategy="target-labels",
            n=5,
            target_labels=["Cepphus grille"],
            valid_labels=valid,
        )


def test_match_or_genus_consistent_requires_hcast():
    preannotations = pd.DataFrame(
        {
            "image_path": ["a.jpg"],
            "cropmodel_label": ["Foo bar"],
            "score": [0.9],
        }
    )
    with pytest.raises(ValueError, match="match_or_genus_consistent"):
        select_images(
            preannotations=preannotations,
            strategy="target-labels",
            n=5,
            target_labels=["Foo bar"],
            ensemble_target_mode="match_or_genus_consistent",
            species_to_genus={"Foo bar": "Foo"},
        )


def test_match_or_genus_consistent_filters_rows():
    sg = {"AAA bbb": "AAA", "CCC ddd": "CCC"}
    preannotations = pd.DataFrame(
        {
            "image_path": ["x.jpg", "y.jpg", "z.jpg"],
            "cropmodel_label": ["AAA bbb", "AAA bbb", "CCC ddd"],
            "score": [0.9, 0.9, 0.9],
            "hcast_species": ["AAA bbb", "XXX yyy", "CCC ddd"],
            "hcast_genus": ["AAA", "XXX", "CCC"],
        }
    )
    chosen, _, stats = select_images(
        preannotations=preannotations,
        strategy="target-labels",
        n=5,
        target_labels=["AAA bbb", "CCC ddd"],
        ensemble_target_mode="match_or_genus_consistent",
        species_to_genus=sg,
    )
    assert "x.jpg" in chosen
    assert "z.jpg" in chosen
    assert "y.jpg" not in chosen
    assert stats["al_target_crop_hits_rows"] == 3
    assert stats["al_target_after_ensemble_rows"] == 2


def test_model_disagreement_strategy_ranking():
    sg = {}
    preannotations = pd.DataFrame(
        {
            "image_path": ["a.jpg", "a.jpg", "b.jpg", "b.jpg", "b.jpg"],
            "cropmodel_label": ["Sp one", "Sp one", "Sp two", "Sp two", "Sp two"],
            "score": [0.9, 0.9, 0.85, 0.85, 0.85],
            "cropmodel_score": [0.9, 0.95, 0.8, 0.85, 0.9],
            "hcast_species": ["Sp other", "Sp other", "Sp two", "Sp alt", "Sp alt"],
            "hcast_genus": ["G", "G", "G2", "G2", "G2"],
            "hcast_species_score": [0.88, 0.9, 0.85, 0.82, 0.87],
        }
    )
    chosen, _, stats = select_images(
        preannotations=preannotations,
        strategy="model-disagreement",
        n=2,
        min_score=0.3,
        species_to_genus=sg,
    )
    assert chosen[0] == "a.jpg"
    assert stats["al_disagreement_boxes_after_filters"] >= 4


def test_row_crop_hcast_disagree_strict_excludes_congener():
    sg = {"Uria aalge": "Uria", "Uria lomvia": "Uria"}
    row_match = pd.Series(
        {
            "cropmodel_label": "Uria aalge",
            "hcast_species": "Uria lomvia",
            "hcast_genus": "Uria",
        }
    )
    assert row_crop_hcast_disagrees(row_match, sg, strict_genus_mismatch=False)
    assert not row_crop_hcast_disagrees(row_match, sg, strict_genus_mismatch=True)


def test_format_ensemble_suggestion_line():
    sg = {"A b": "A"}
    row_agree = pd.Series({"cropmodel_label": "A b", "hcast_species": "A b", "hcast_genus": "A"})
    assert "species agreement" in format_ensemble_suggestion_line(row_agree, sg)
    row_genus = pd.Series({"cropmodel_label": "A b", "hcast_species": "A c", "hcast_genus": "A"})
    assert "genus A" in format_ensemble_suggestion_line(row_genus, sg)
    row_amb = pd.Series({"cropmodel_label": "A b", "hcast_species": "X y", "hcast_genus": "X"})
    assert "ambiguous" in format_ensemble_suggestion_line(row_amb, sg)


class _StubCropModel:
    """Stands in for CropModel: apply_temperature only needs a forward and an instance dict.

    Patching the real class lets us assert the wrapper divides logits without loading a
    130 MB checkpoint. The end-to-end check against a3dc30a0 lives in JOB_LEDGER.md 39825931.
    """

    def forward(self, x, metadata=None):
        return x * 1.0


def test_apply_temperature_divides_logits_and_preserves_argmax(monkeypatch):
    import torch
    from src import classification

    monkeypatch.setattr(classification, "CropModel", _StubCropModel)
    logits = torch.tensor([[4.0, 1.0, 0.5], [0.2, 3.0, 2.9]])

    m = _StubCropModel()
    raw = m.forward(logits)
    classification.apply_temperature(m, 4.0)
    cal = m.forward(logits)

    assert torch.allclose(cal, raw / 4.0)
    # The whole scheme rests on this: scaling must never rewrite a species label.
    assert torch.equal(raw.argmax(1), cal.argmax(1))
    # ...and it must soften, not sharpen, for T > 1.
    assert cal.softmax(1).max(1).values.max() < raw.softmax(1).max(1).values.max()


def test_apply_temperature_is_idempotent(monkeypatch):
    """Re-applying must replace the scaling, not compound it — the pipeline calls this on a
    model that may already have been scaled by an earlier stage."""
    import torch
    from src import classification

    monkeypatch.setattr(classification, "CropModel", _StubCropModel)
    logits = torch.tensor([[4.0, 1.0, 0.5]])
    m = _StubCropModel()
    classification.apply_temperature(m, 4.0)
    once = m.forward(logits)
    classification.apply_temperature(m, 4.0)
    assert torch.allclose(m.forward(logits), once)


@pytest.mark.parametrize("value", [0, -1.0])
def test_apply_temperature_rejects_nonpositive(value, monkeypatch):
    from src import classification

    monkeypatch.setattr(classification, "CropModel", _StubCropModel)
    with pytest.raises(ValueError):
        classification.apply_temperature(_StubCropModel(), value)


def test_apply_temperature_none_and_one_are_noops(monkeypatch):
    import torch
    from src import classification

    monkeypatch.setattr(classification, "CropModel", _StubCropModel)
    logits = torch.tensor([[4.0, 1.0, 0.5]])
    for value in (None, 1.0):
        m = _StubCropModel()
        classification.apply_temperature(m, value)
        assert torch.allclose(m.forward(logits), logits)


def test_human_review_defaults_are_on_the_calibrated_scale():
    """Guards the scale coupling. These defaults assume classification_model.temperature is
    applied at load; on the raw max-softmax scale a 0.50 cut reviews almost nothing, which is
    exactly the silent failure this pairing is meant to prevent."""
    from src.active_learning import human_review

    predictions = pd.DataFrame({
        "image_path": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
        "score": [0.9, 0.9, 0.9, 0.5],          # last box fails the detection gate
        "cropmodel_score": [0.02, 0.35, 0.95, 0.35],
    })
    confident, uncertain = human_review(predictions)

    assert list(uncertain.image_path) == ["b.jpg"]      # inside [0.05, 0.50]
    assert list(confident.image_path) == ["c.jpg"]      # above review_high
    # a.jpg is below review_low; d.jpg never cleared min_detection_score.
    assert "a.jpg" not in set(uncertain.image_path) | set(confident.image_path)
    assert "d.jpg" not in set(uncertain.image_path) | set(confident.image_path)


def test_human_review_routes_confident_disagreement():
    """A confident CropModel label that H-CAST contradicts must reach review, not auto-annotation.

    This is the dolphin case: cropmodel_score 0.998 sits far above review_high, so the
    confidence band alone would auto-annotate a Tursiops as Larus delawarensis.
    """
    import pandas as pd

    from src.active_learning import human_review

    df = pd.DataFrame({
        "image_path": ["a.jpg", "b.jpg", "c.jpg"],
        "score": [0.9, 0.9, 0.9],
        "cropmodel_score": [0.998, 0.998, 0.30],
        "cropmodel_label": ["Larus delawarensis", "Larus delawarensis", "Larus argentatus"],
        "hcast_species": ["Tursiops truncatus", "Larus delawarensis", "Larus argentatus"],
    })
    confident, uncertain = human_review(df, min_detection_score=0.7, review_low=0.05, review_high=0.5)

    assert set(uncertain["image_path"]) == {"a.jpg", "c.jpg"}
    assert uncertain.set_index("image_path").loc["a.jpg", "review_reason"] == "disagreement"
    assert uncertain.set_index("image_path").loc["c.jpg", "review_reason"] == "low_confidence"
    # The agreeing, confident box is still auto-annotated.
    assert set(confident["image_path"]) == {"b.jpg"}

    # Opting out restores the band-only behaviour.
    _, band_only = human_review(df, min_detection_score=0.7, review_on_disagreement=False)
    assert set(band_only["image_path"]) == {"c.jpg"}


def test_human_review_without_hcast_columns():
    """No hcast_* columns (hierarchical.checkpoint: null) must behave exactly as before."""
    import pandas as pd

    from src.active_learning import human_review

    df = pd.DataFrame({
        "image_path": ["a.jpg", "b.jpg"],
        "score": [0.9, 0.9],
        "cropmodel_score": [0.998, 0.30],
        "cropmodel_label": ["Larus delawarensis", "Larus argentatus"],
    })
    confident, uncertain = human_review(df, min_detection_score=0.7)
    assert set(uncertain["image_path"]) == {"b.jpg"}
    assert set(confident["image_path"]) == {"a.jpg"}


def test_review_holdout_follows_the_detector(tmp_path):
    """A detector swap holds every uncertain frame out of the report until reviewed; the hold
    persists (as pending) under the same detector, and a flight with no reviews is untouched."""
    from src.active_learning import review_holdout, write_review_provenance

    args = dict(image_dir=str(tmp_path), uncertain_images=["/x/a.jpg"], pool_images=["a.jpg", "b.jpg"])

    assert review_holdout(detector="old", has_reviews=False, **args) == (False, set())
    # reviews that predate the provenance file cannot be trusted for a new detector
    assert review_holdout(detector="old", has_reviews=True, **args) == (True, {"a.jpg"})

    write_review_provenance(str(tmp_path), "old", {"a.jpg"})
    assert review_holdout(detector="old", has_reviews=True, **args) == (False, {"a.jpg"})
    # once a.jpg is reviewed it leaves the pool and the hold lifts
    assert review_holdout(detector="old", has_reviews=True, **{**args, "uncertain_images": [], "pool_images": ["b.jpg"]}) == (False, set())
    assert review_holdout(detector="new", has_reviews=True, **{**args, "uncertain_images": ["b.jpg"]}) == (True, {"a.jpg", "b.jpg"})


def test_human_review_small_flight_reviews_everything():
    from src.active_learning import human_review

    df = pd.DataFrame({
        "image_path": ["a.jpg", "b.jpg", "c.jpg"],
        "score": [0.9, 0.9, 0.5],               # c.jpg fails the detection floor
        "cropmodel_score": [0.95, 0.35, 0.95],  # a.jpg is confident
    })
    confident, uncertain = human_review(df, review_all_below=25)
    assert confident.empty
    assert list(uncertain.image_path) == ["a.jpg", "b.jpg"]
    assert set(uncertain.review_reason) == {"small_flight"}

    # A flight at or above the threshold, or a count that includes annotated frames, is unchanged.
    confident, uncertain = human_review(df, review_all_below=2)
    assert list(confident.image_path) == ["a.jpg"]
    confident, _ = human_review(df, review_all_below=25, n_flight_frames=40)
    assert list(confident.image_path) == ["a.jpg"]


def test_draw_test_frames_holds_the_draw_until_annotated(tmp_path):
    pool = [f"{tmp_path}/{i}.jpg" for i in range(50)]
    draw = draw_test_frames(pool, str(tmp_path), 5)
    names = [os.path.basename(p) for p in draw]
    assert len(set(draw)) == 5 and sorted(pending_test_uploads(str(tmp_path))) == sorted(names)

    mark_test_uploaded(str(tmp_path), names)
    assert set(draw_test_frames(pool, str(tmp_path), 5)) == set(draw)  # uploaded, not annotated: no new draw
    assert pending_test_uploads(str(tmp_path)) == []

    rest = [p for p in pool if p not in draw[:2]]  # two were annotated and left the pool
    topped_up = draw_test_frames(rest, str(tmp_path), 5)
    assert len(topped_up) == 5 and set(draw[2:]) < set(topped_up)
    assert len(pending_test_uploads(str(tmp_path))) == 2


def test_projects_target_seals_and_whales():
    from src.project_labels import load_projects

    taxonomy = Path(__file__).resolve().parent.parent / "transformed_taxonomy.json"
    targets = {name: get_leaf_labels_for_taxonomy_aliases(taxonomy, cfg.active_learning.taxonomy_aliases)
               for name, cfg in load_projects().items()}
    assert {"Pusa hispida", "Erignathus barbatus", "Phoca vitulina"} <= targets["arctic"]
    assert {"Eubalaena glacialis", "Physeter macrocephalus"} <= targets["neaq"]
    assert not {"Delphinus delphis", "Phocoena phocoena"} & targets["neaq"]
