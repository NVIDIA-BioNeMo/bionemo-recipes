# BioNeMo Stitch examples' NeMo RL stack. Its bundled AutoModel predates Decision.
ARG BASE_IMAGE=svcbionemo023/bionemo-framework:nemo-rl-ci-9a842983-amd64@sha256:b246d90d969277441bbce418bd895c3f9a4ef5e0ab47587b6f4e0c91ad84af48
FROM ${BASE_IMAGE}
ENV PATH=/opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin:${PATH} \
    PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
WORKDIR /opt/decision-genomics
COPY pyproject.toml README.md /opt/stitch/
COPY src /opt/stitch/src
COPY --from=automodel pyproject.toml README.md LICENSE /opt/automodel/
COPY --from=automodel nemo_automodel /opt/automodel/nemo_automodel
RUN uv pip install --python "$(which python)" --no-deps /opt/stitch /opt/automodel && \
    uv pip install --python "$(which python)" transformers==5.22.2 pytest==8.4.2 && \
    python -c 'import bionemo_stitch; from nemo_automodel.components.models.nemotron_decision import NemotronForDecision'
COPY examples/decision-genomics ./
