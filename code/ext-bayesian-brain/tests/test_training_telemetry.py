import json,math,torch,pytest
from pathlib import Path
from brain3.train_telemetry import TrainingTelemetry,gradient_measurement
from brain3.block_lm import BlockLMConfig,Brain3BlockLM,language_loss


def test_measured_every_real_gradient_with_precise_group_norm(tmp_path):
    torch.manual_seed(34)
    cfg=BlockLMConfig(vocab_size=40,dim=16,conv_channels=16,dilations=(1,2),ticks=2,n_anchors=3)
    f=Brain3BlockLM(cfg)
    data=torch.randint(1,40,(1,22))
    loss=language_loss(f.language_logits(data),data)
    loss.backward()
    exact=float(torch.stack([p.grad.square().sum() for p in f.parameters()
                             if p.grad is not None]).sum().sqrt())
    clip_rms=1e-4
    m=gradient_measurement(f,clip_rms=clip_rms,measured_loss=loss)
    assert m["measured_loss"]==pytest.approx(float(loss.detach()),rel=1e-6)
    assert m["gradient_norm"]==pytest.approx(exact,rel=1e-5)
    assert m["gradient_elements"]>0
    assert float(m["_device_gradient_groups"]["lm_head"])>0
    after=float(torch.stack([p.grad.square().sum() for p in f.parameters()
                             if p.grad is not None]).sum().sqrt())
    threshold=clip_rms*math.sqrt(m['gradient_elements'])
    assert after==pytest.approx(min(threshold,exact),rel=1e-4)
    assert 0<m["gradient_clip_factor"]<=1.0


def test_telemetry_jsonl_append_only_and_serializable(tmp_path):
    p=tmp_path/"live.jsonl"
    t=TrainingTelemetry(p,run="test1",checkpoint="test.pt",
        corpus_id="only_train",train_path="train.npy",
        val_path="val.npy",initial_step=0,model_dim=1024,seed=2)
    t.log("step",mode="language",loss=2.3,
          gradient_norm=1.4,global_step=1,
          gradient_groups={"liquid":0.4})
    t.log("pause",global_step=1)
    t.close()
    assert [x["event"] for x in map(json.loads,p.read_text(encoding="utf8").splitlines())]==["start","step","pause"]
    other=TrainingTelemetry(p,run="test2",checkpoint="test.pt",
        corpus_id="only_train",train_path="train.npy",
        val_path="val.npy",initial_step=1,model_dim=1024,seed=2)
    other.close()
    assert len(p.read_text(encoding="utf8").splitlines())==4
