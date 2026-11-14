"""One guided CPU tuning and model deletion flow over isolated application fakes."""
from __future__ import annotations

from types import SimpleNamespace

from textual.widgets import Button, Checkbox, Input

from fakes import FakeRunner, ok, wait_for
from llamactl.config import Preset, Profile
from llamactl.screens.delete_model import DeleteModelScreen
from llamactl.screens.tune import TuneScreen
from test_ui_models import ready
from test_ui_shell import SIZE, make_app


async def test_cpu_tune_acceptance_and_confirmed_model_deletion(ui_env: SimpleNamespace) -> None:
    """CPU mode is opt-in on a GPU host; deletion requires its own file confirmation.

    Args:
        ui_env: Temporary model, state and fake hardware.

    Returns:
        None.
    """
    model = ui_env.add_model()
    ui_env.cfg.set_preset(str(model), Preset("chat", Profile(ctx_size=8192, parallel=1)))
    app = make_app(ui_env, runner=FakeRunner(ok()))
    async with app.run_test(size=SIZE) as pilot:
        await ready(pilot, app)
        app.open_tune(str(model), "chat")
        assert await wait_for(pilot, lambda: isinstance(app.screen, TuneScreen))
        tune = app.screen
        assert tune.state == "setup" and not tune.query_one("#t_cpu_only", Checkbox).value
        tune.query_one("#t_cpu_only", Checkbox).value = True
        await pilot.pause()
        assert tune.query_one("#t_placement", Checkbox).disabled
        tune.query_one("#t_context", Input).value = "4096"
        tune.query_one("#start", Button).press()
        assert await wait_for(pilot, lambda: tune.state == "done")
        assert tune.outcome.result.best.profile.cpu_only
        assert not ui_env.cfg.preset(str(model), "chat").profile.cpu_only
        tune.query_one("#use", Button).press()
        assert await wait_for(pilot, lambda: app.screen is not tune)
        assert ui_env.cfg.preset(str(model), "chat").profile.cpu_only
        app.delete_model(str(model))
        assert await wait_for(pilot, lambda: isinstance(app.screen, DeleteModelScreen))
        assert app.screen.plan.files[0].path == model
        app.screen.query_one("#delete_cancel", Button).press()
        assert await wait_for(pilot, lambda: not isinstance(app.screen, DeleteModelScreen))
        assert model.exists() and ui_env.cfg.preset(str(model), "chat") is not None
        app.delete_model(str(model))
        assert await wait_for(pilot, lambda: isinstance(app.screen, DeleteModelScreen))
        app.screen.query_one("#delete_confirm", Button).press()
        assert await wait_for(pilot, lambda: not app._deleting_models and not model.exists())
        assert ui_env.cfg.preset(str(model), "chat") is None
        assert str(model) not in app.infos and model not in app.models
