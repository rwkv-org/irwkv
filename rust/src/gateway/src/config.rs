// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::Deserialize;

#[derive(Parser)]
#[command(version, about)]
pub struct Config {
    #[arg(long, env, default_value = "127.0.0.1:4001")]
    pub listen: SocketAddr,

    #[arg(long, env, default_value = "http://127.0.0.1:4000")]
    pub control_plane_url: reqwest::Url,

    #[arg(long, env, hide_env_values = true)]
    pub database_url: String,

    #[arg(long, env = "LITELLM_MASTER_KEY", hide_env_values = true)]
    master_key: Option<String>,

    #[arg(long, env = "LITELLM_SALT_KEY", hide_env_values = true)]
    pub salt_key: Option<String>,

    #[arg(long, env, default_value = "/opt/litellm/config.yaml")]
    config_yaml: PathBuf,

    #[arg(long, env, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..))]
    pub sync_interval_secs: u64,

    #[arg(long, env, default_value_t = 14400, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_timeout_secs: u64,

    #[arg(long, env, default_value_t = 4096)]
    pub pool_max_idle_per_host: usize,
}

#[derive(Deserialize)]
struct LiteLlmConfig {
    general_settings: GeneralSettings,
}

#[derive(Deserialize)]
struct GeneralSettings {
    master_key: String,
}

impl Config {
    pub fn master_key(&mut self) -> Result<String> {
        let key = match self.master_key.take() {
            Some(key) => key,
            None => {
                let file = std::fs::File::open(&self.config_yaml)
                    .context("set LITELLM_MASTER_KEY or provide a readable --config-yaml")?;
                let config: LiteLlmConfig = yaml_serde::from_reader(file).map_err(|_| {
                    anyhow::anyhow!("invalid LiteLLM YAML or missing general_settings.master_key")
                })?;
                let key = config.general_settings.master_key;
                match key.strip_prefix("os.environ/") {
                    Some(name) => {
                        std::env::var(name).context("missing master key environment variable")?
                    }
                    None => key,
                }
            }
        };
        ensure!(!key.trim().is_empty(), "empty LiteLLM master key");
        Ok(key)
    }
}
