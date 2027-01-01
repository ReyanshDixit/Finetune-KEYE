from __future__ import annotations

import threading

from orchestrator.gemma_backend import PROFILES
from orchestrator.ollama_backend import ModelUnavailableError


FULL_PROFILES = ("full-q4", "full-q5")


class NativeProfileController:
    def __init__(self, paths, factory):
        if set(paths) != set(FULL_PROFILES):
            raise ValueError("Both full candidate profiles must be configured")
        self.paths = dict(paths)
        self.factory = factory
        self.operation = threading.Lock()
        self.state_lock = threading.Lock()
        self.state = "unavailable"
        self.profile = None
        self.runtime = None
        self.context = None
        self.revision = 0

    def snapshot(self):
        with self.state_lock:
            return {
                "switch_state": self.state,
                "model_profile": self.profile,
                "model_profiles": [{"profile": name, "digest": PROFILES[name].digest} for name in FULL_PROFILES],
                "profile_revision": self.revision,
            }

    def _publish(self, state, profile=None):
        with self.state_lock:
            self.state, self.profile = state, profile
            self.revision += 1

    def _stop(self):
        if self.context is None:
            return
        provider = self.runtime.primary_model
        self.context.__exit__(None, None, None)
        if provider.process.poll() is None:
            raise RuntimeError("Previous native process still running")
        self.context = self.runtime = None

    def switch(self, profile):
        if not isinstance(profile, str) or profile not in self.paths:
            raise ModelUnavailableError("Unknown full candidate profile", retryable=False)
        with self.operation:
            if self.state == "blocked":
                raise ModelUnavailableError("Native process cleanup could not be confirmed; restart required", retryable=False)
            if self.state == "ready" and self.profile == profile:
                try:
                    self.runtime.primary_model.probe()
                    return self.runtime
                except (ModelUnavailableError, OSError):
                    pass
            self._publish("switching")
            try:
                self._stop()
            except BaseException:
                self._publish("blocked")
                raise
            try:
                context = self.factory(profile, self.paths[profile])
                runtime = context.__enter__()
            except ModelUnavailableError:
                self._publish("unavailable")
                raise
            except BaseException:
                self._publish("blocked")
                raise
            self.context, self.runtime = context, runtime
            try:
                provider = runtime.primary_model
                if (provider.expected_digest != PROFILES[profile].digest
                        or provider.adapter_id != PROFILES[profile].adapter_id):
                    raise ModelUnavailableError("Unexpected candidate identity", retryable=False)
                provider.probe()
            except BaseException:
                try:
                    self._stop()
                except BaseException:
                    self._publish("blocked")
                    raise
                self._publish("unavailable")
                raise
            self._publish("ready", profile)
            return runtime

    def close(self):
        with self.operation:
            try:
                self._stop()
            except BaseException:
                self._publish("blocked")
                raise
            self._publish("unavailable")
