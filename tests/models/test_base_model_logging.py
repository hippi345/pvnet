"""Tests that Hugging Face load paths use logging instead of print."""

import logging

from pvnet.models import BaseModel


def _save_model_for_load(
    tmp_path,
    late_fusion_model,
    raw_late_fusion_model_kwargs,
    data_config_path,
) -> str:
    import pvnet.model_cards

    card_path = (
        f"{pvnet.model_cards.__path__[0]}/empty_model_card_template.md"
    )
    model_config = {
        "_target_": "pvnet.models.LateFusionModel",
        **raw_late_fusion_model_kwargs,
    }
    model_output_dir = tmp_path / "saved_model"
    late_fusion_model.save_pretrained(
        save_directory=str(model_output_dir),
        model_config=model_config,
        data_config_path=data_config_path,
        wandb_repo="test",
        wandb_ids="abc",
        card_template_path=card_path,
        push_to_hub=False,
    )
    return str(model_output_dir)


def test_from_pretrained_local_logs_via_logger_not_stdout(
    caplog,
    capsys,
    tmp_path,
    late_fusion_model,
    raw_late_fusion_model_kwargs,
    data_config_path,
):
    model_output_dir = _save_model_for_load(
        tmp_path,
        late_fusion_model,
        raw_late_fusion_model_kwargs,
        data_config_path,
    )

    caplog.set_level(logging.INFO, logger="pvnet.models.base_model")
    BaseModel.from_pretrained(model_id=model_output_dir, revision=None)

    captured = capsys.readouterr()
    assert "Loading model from local directory" not in captured.out
    assert any(
        record.message.startswith("Loading model from local directory")
        and model_output_dir in record.message
        for record in caplog.records
        if record.levelno == logging.INFO
    )


def test_get_data_config_local_logs_via_logger_not_stdout(
    caplog,
    capsys,
    tmp_path,
    late_fusion_model,
    raw_late_fusion_model_kwargs,
    data_config_path,
):
    model_output_dir = _save_model_for_load(
        tmp_path,
        late_fusion_model,
        raw_late_fusion_model_kwargs,
        data_config_path,
    )

    caplog.set_level(logging.INFO, logger="pvnet.models.base_model")
    BaseModel.get_data_config(model_id=model_output_dir, revision=None)

    captured = capsys.readouterr()
    assert "Loading data config from local directory" not in captured.out
    assert any(
        record.message.startswith("Loading data config from local directory")
        and model_output_dir in record.message
        for record in caplog.records
        if record.levelno == logging.INFO
    )