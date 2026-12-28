"""Run one supervised tabletop pick using backend-specific motion and evidence."""


class CycleFailed(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"{report['failed_stage']}: {report['error']}")


def run_cycle(backend, observer=None):
    """Abort on the first failure, preserving both the stage and cleanup outcome."""
    if observer is None and getattr(backend, "requires_object_observation", False) is True:
        raise ValueError("This backend requires a live object observer")
    completed = []
    evidence = {}
    stages = [("prepare", backend.prepare)]
    if observer is not None:
        stages.append(("confirm_start_target", observer.check_target))
    stages.extend([("open_hand", backend.open_hand), ("approach", backend.approach)])
    if observer is not None:
        if getattr(backend, "supports_target_correction", False) is True:
            stages.append(("correct_descent_target", lambda: backend.correct_target(
                observer.refresh_target()["target_sdk_pose"])))
        else:
            stages.append(("confirm_descent_target", observer.check_target))
    stages.append(("descend", backend.descend))
    if observer is not None:
        stages.append(("confirm_closure_target", observer.check_target))
    stages.extend([("close_hand", backend.close_hand), ("lift", backend.lift),
                   ("verify_lift", backend.verify_lift)])
    if observer is not None:
        stages.extend([("verify_object_lift", observer.verify_lift),
                       ("lower_to_fixture", backend.lower_to_fixture),
                       ("verify_object_return", observer.verify_return)])
    stages.append(("finish", backend.finish))
    for stage, action in stages:
        try:
            measurement = action()
            if stage in ("correct_descent_target", "verify_lift", "verify_object_lift",
                         "verify_object_return"):
                if not isinstance(measurement, dict) or not measurement:
                    raise RuntimeError("Verification returned no measurements")
                evidence[stage] = measurement
            completed.append(stage)
        except (Exception, KeyboardInterrupt) as error:
            report = dict(outcome="failed", failed_stage=stage, completed=completed,
                          evidence=evidence, error=f"{type(error).__name__}: {error}")
            try:
                backend.abort()
            except (Exception, KeyboardInterrupt) as stop_error:
                report["abort_error"] = f"{type(stop_error).__name__}: {stop_error}"
            raise CycleFailed(report) from error
    return dict(outcome="verified", completed=completed, evidence=evidence)
