from biomech.config import REFERENCES, ProcessingConfig
from biomech.metrics import analyze
from biomech.report import build_markdown, evaluate
from tests.synthetic import lateral_gait


def test_reference_classification():
    ref = REFERENCES["cadence_spm"]
    assert ref.classify(175) == "ok"
    assert ref.classify(165) == "atenção"
    assert ref.classify(150) == "risco"


def test_low_cadence_flagged_in_report():
    lm, fps = lateral_gait(cadence_spm=150)
    res = analyze(lm, lm, fps, "lateral", ProcessingConfig(runner_height_cm=170))
    f = {x.key: x for x in evaluate(res)}
    assert f["cadence_spm"].status == "risco"
    md = build_markdown(res)
    assert "Cadência" in md and "Pontos de atenção" in md
