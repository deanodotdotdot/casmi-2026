# Historical input path recovery

The manager reported disappearance of `/home/dean/mass-spec-c3-round10` during the BRICS generation run. The live job completed all 4,901 tasks using inputs already loaded; its original source manifest remains unchanged. No stage failed and no chemistry fallback occurred.

Subsequent stages use `rankers/dn15_assembly/recovery.py`, a separately committed launcher mapping historical paths in memory to the manager's private recovery mirror. Every required recovered file must match its original SHA256 from the immutable `inputs.json`; each stage records its mapping separately. The generator, settings, candidate ordering and baseline are unchanged. Spawned workers repeat only path setup, not input loading.

The probability archive was not yet recovered when this launcher was introduced. Common probability parity (154,642 identical values) and selector/cost parity were completed and committed before disappearance. Conditional feature extraction now omits an unused historical probability-job index once that common control check exists; no requested task or computed feature changes. Audit still requires the exact original probability hash and will wait for recovery rather than substituting a different archive.

Original producer/evaluator commits and corrected stage source are verified separately. Manager recovery evidence is at `/home/dean/mass-spec-dn15-manager/results/dn15/manager/recovery_attempt_1.json`. Private generation checkpoints and all completed evidence are preserved. No original pin was rewritten or reblessed.
