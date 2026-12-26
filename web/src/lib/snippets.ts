import type {
  CatalogModelV2,
  FitTier,
  KvQuantMode,
} from '../types/benchmark';

export type SnippetFormatId =
  | 'ollama'
  | 'continue'
  | 'roocode'
  | 'openwebui'
  | 'litellm';

export interface ConfigSnippetSpec {
  id: SnippetFormatId;
  label: string;
  filenameHint: string;
  code: string;
}

export function buildModelConfigSnippets(
  model: CatalogModelV2,
  selectedCtx: number,
  kvQuant: KvQuantMode,
  fitTier: FitTier
): ConfigSnippetSpec[] {
  const needsQ8Kv = kvQuant === 'q8_0' || fitTier === 'fit_q8_kv';
  const envPrefix = needsQ8Kv
    ? 'OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 '
    : 'OLLAMA_FLASH_ATTENTION=1 ';

  const ollamaCode = needsQ8Kv
    ? `# 1. Start or ensure Ollama daemon runs with Q8_0 Flash-Attention KV-Cache\n${envPrefix}ollama serve &\n\n# 2. Pull & launch ${model.short_name} (${selectedCtx.toLocaleString('en-US')} token window)\nollama run ${model.model_id}`
    : `# Pull & launch ${model.short_name} (${selectedCtx.toLocaleString('en-US')} token window)\n${envPrefix}ollama run ${model.model_id}`;

  const continueYaml = `# ~/.continue/config.yaml
models:
  - name: "${model.short_name} (${model.quantization})"
    provider: ollama
    model: "${model.model_id}"
    apiBase: "http://localhost:11434"
    contextLength: ${selectedCtx}
    roles:
      - chat
      - edit
      - apply
    completionOptions:
      temperature: 0.2
      maxTokens: ${Math.min(8192, Math.floor(selectedCtx / 2))}`;

  const rooCodeJson = JSON.stringify(
    {
      apiProfiles: {
        [model.repo_slug]: {
          apiProvider: 'ollama',
          ollamaBaseUrl: 'http://localhost:11434',
          ollamaModelId: model.model_id,
          ollamaNumCtx: selectedCtx,
          modelTemperature: 0.15,
          thinkLenZeroPatched: model.think_len_zero_patched,
        },
      },
    },
    null,
    2
  );

  const openWebUiModelfile = `# Modelfile — OpenWebUI / Custom Context Profile
FROM ${model.model_id}
PARAMETER num_ctx ${selectedCtx}
PARAMETER temperature 0.2
PARAMETER top_p 0.9

# Register local profile:
# ollama create ${model.repo_slug}-${Math.round(selectedCtx / 1024)}k -f ./Modelfile`;

  const liteLlmCurl = `# litellm_config.yaml
# model_list:
#   - model_name: ${model.repo_slug}
#     litellm_params:
#       model: ollama_chat/${model.model_id}
#       api_base: http://localhost:11434

curl -sS http://localhost:11434/api/chat \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${model.model_id}",
    "stream": false,
    "options": {
      "num_ctx": ${selectedCtx},
      "temperature": 0.2
    },
    "messages": [
      { "role": "user", "content": "Write a zero-allocation Rust ring buffer." }
    ]
  }'`;

  return [
    {
      id: 'ollama',
      label: 'ollama run',
      filenameHint: needsQ8Kv ? 'Shell (Auto Q8_0 KV)' : 'Shell CLI',
      code: ollamaCode,
    },
    {
      id: 'continue',
      label: 'Continue.dev',
      filenameHint: '~/.continue/config.yaml',
      code: continueYaml,
    },
    {
      id: 'roocode',
      label: 'RooCode / Cline',
      filenameHint: 'roo_cline_settings.json',
      code: rooCodeJson,
    },
    {
      id: 'openwebui',
      label: 'OpenWebUI / Modelfile',
      filenameHint: 'Modelfile',
      code: openWebUiModelfile,
    },
    {
      id: 'litellm',
      label: 'LiteLLM / cURL',
      filenameHint: 'REST / Proxy',
      code: liteLlmCurl,
    },
  ];
}
