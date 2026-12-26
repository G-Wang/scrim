FROM rust:1.100.0-trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libvulkan1 \
    libvulkan-dev \
    mesa-vulkan-drivers \
    vulkan-tools \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN rustup component add rustfmt clippy

# Detect the single Lavapipe software Vulkan ICD for this architecture, link it
# to an arch-neutral path outside /usr/share/vulkan/icd.d/, and verify it loads.
RUN set -eux; \
    mkdir -p /etc/vulkan; \
    ICD_MATCHES="$(find /usr/share/vulkan/icd.d -maxdepth 1 \( -name 'lvp_icd.json' -o -name 'lvp_icd.*.json' \) | sort)"; \
    COUNT="$(printf '%s\n' "$ICD_MATCHES" | grep -c .)"; \
    test "$COUNT" -eq 1; \
    ln -s "$ICD_MATCHES" /etc/vulkan/scrim-lvp.json; \
    VK_DRIVER_FILES=/etc/vulkan/scrim-lvp.json \
    VK_ICD_FILENAMES=/etc/vulkan/scrim-lvp.json \
    vulkaninfo --summary

RUN useradd --create-home --shell /bin/bash scrim \
    && mkdir -p /home/scrim/.cargo /workspaces/scrim \
    && chown -R scrim:scrim /home/scrim/.cargo /workspaces/scrim \
    && chmod -R a+rX /usr/local/cargo /usr/local/rustup

ENV CARGO_HOME=/home/scrim/.cargo
ENV PATH="/home/scrim/.cargo/bin:${PATH}"
ENV VK_DRIVER_FILES=/etc/vulkan/scrim-lvp.json
ENV VK_ICD_FILENAMES=/etc/vulkan/scrim-lvp.json
ENV CARGO_TERM_COLOR=always

USER scrim
WORKDIR /workspaces/scrim

# Verify non-root user can write Cargo registry/cache and workspace directory.
RUN test -w "$CARGO_HOME" && test -w /workspaces/scrim
