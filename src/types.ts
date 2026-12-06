// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import type { GenerateContentConfig } from '@google/genai';
import type { AuthClient } from 'google-auth-library';
import type { Bucket } from 'smart-limit';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Result of every call; only factory functions throw on invalid options. */
export type Result<T, E> = { ok: true; data: T } | { ok: false; error: E };

/**
 * **Options for `createGenaiClient`**.
 *
 * - without `vertex`: Gemini Developer API (AI Studio); `apiKey` defaults to `GEMINI_API_KEY`
 * - `vertex`: Vertex AI config or `true` to read from env
 * - `env`: source for defaults (default `process.env`); never reads `.env` files directly
 * - `timeoutMs`: HTTP timeout per call (default 120 s)
 * - `baseUrl`: custom API endpoint URL
 * - `defaults`: request defaults and Gemini config (see `GenaiDefaults`)
 * - `batchWaitSec`: collection window for batch calls in seconds (default 10, range 1–600)
 */
export type GenaiClientOptions = {
    apiKey?: string;
    vertex?: boolean | GenaiVertexOptions;
    env?: Readonly<Record<string, string | undefined>>;
    timeoutMs?: number;
    baseUrl?: string;
    defaults?: GenaiDefaults;
    batchWaitSec?: number;
};

/**
 * **Request defaults**: any request field except `messages`, plus Gemini `config`.
 *
 * - request fields override defaults
 * - `max_tokens` and `max_completion_tokens` count as one field; either replaces both defaults
 * - `config` merges with call `config` per field; `thinkingConfig` merges per member
 * - `reasoning_effort`, `thinkingBudget` and `thinkingLevel` count as one setting; call sets one → all three replaced
 */
export type GenaiDefaults = Omit<GenaiRequest, 'messages'> & { config?: GenerateContentConfig };

/**
 * **Vertex AI configuration**: `project`, `location`, `bucket`, and `credentialsFile` fall back to env vars.
 *
 * - `project`: Google Cloud project ID (env `GOOGLE_CLOUD_PROJECT`)
 * - `location`: region (env `GOOGLE_CLOUD_LOCATION`, default `global`)
 * - `bucket`: Cloud Storage bucket for batch files (env `VERTEX_BATCH_BUCKET`)
 * - `credentialsFile`: service account or ADC JSON file (env `GOOGLE_APPLICATION_CREDENTIALS`, else gcloud ADC)
 * - `authClient`: custom AuthClient instance
 * - `storageUrl`: custom Cloud Storage endpoint URL
 */
export type GenaiVertexOptions = {
    project?: string;
    location?: string;
    bucket?: string;
    credentialsFile?: string;
    authClient?: AuthClient;
    storageUrl?: string;
};

/** Role of chat message: `system`, `developer`, `user`, `assistant`, or `tool`. */
export type GenaiRole = 'system' | 'developer' | 'user' | 'assistant' | 'tool';

/** Text part of message in OpenAI format. */
export type GenaiTextPart = { type: 'text'; text: string };

/**
 * **Image part of user message in OpenAI format**.
 *
 * - `url`: base64 data URL (e.g. `data:image/png;base64,...`), sent as Gemini `inlineData`
 * - `detail`: accepted for OpenAI compatibility, not sent to Gemini
 */
export type GenaiImagePart = {
    type: 'image_url';
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    image_url: { url: string; detail?: 'auto' | 'low' | 'high' };
};

/** Part of message: text, or image in user message. */
export type GenaiContentPart = GenaiTextPart | GenaiImagePart;

/**
 * **Chat message in OpenAI format**.
 *
 * - `assistant`: previous model turn; `content` may be `null` when `tool_calls` present
 * - `tool`: tool execution result for `tool_call_id`
 */
export type GenaiMessage =
    | { role: 'system' | 'developer' | 'user'; content: string | GenaiContentPart[] }
    | {
          role: 'assistant';
          content: string | GenaiTextPart[] | null;
          // biome-ignore lint/style/useNamingConvention: OpenAI field name
          tool_calls?: GenaiToolCall[];
      }
    | {
          role: 'tool';
          // biome-ignore lint/style/useNamingConvention: OpenAI field name
          tool_call_id: string;
          content: string | GenaiTextPart[];
      };

/**
 * **Function tool declaration in OpenAI format**.
 *
 * - `name`: 1–128 characters (`[A-Za-z0-9_.:-]`)
 * - `parameters`: JSON Schema for function arguments (sent as `parametersJsonSchema`)
 * - `parameters` on Vertex batch: sent as typed `parameters`; other keywords → `invalid_request` at `requestBytes`/`submit`
 * - `strict`: accepted for OpenAI compatibility, not sent to Gemini
 */
export type GenaiTool = {
    type: 'function';
    function: { name: string; description?: string; parameters?: Record<string, unknown>; strict?: boolean | null };
};

/** Tool selection mode: `auto`, `none`, `required`, or specific function object. */
export type GenaiToolChoice = 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };

/**
 * **Tool call in assistant message**.
 *
 * - `id`: Gemini call id or generated `call_...` identifier
 * - `function.arguments`: arguments encoded as JSON string
 * - `extra_content.google.thought_signature`: Gemini 3 thought signature
 */
export type GenaiToolCall = {
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
    // biome-ignore lint/style/useNamingConvention: OpenAI-compatible field name
    extra_content?: { google?: { thought_signature?: string } };
};

/**
 * **Response format specification**.
 *
 * - `json_schema`: JSON constrained by `schema` (sent as `responseJsonSchema`)
 * - `json_schema` on Vertex batch: `required` lists not sent, fields may be missing; validate parsed answer
 * - `json_schema` on Vertex batch: sent as typed `responseSchema`; other keywords → `invalid_request` at `requestBytes`/`submit`
 * - `json_object`: unconstrained JSON output (`responseMimeType: application/json`)
 * - `text`: plain text output
 */
export type GenaiResponseFormat =
    | { type: 'text' }
    | { type: 'json_object' }
    | {
          type: 'json_schema';
          // biome-ignore lint/style/useNamingConvention: OpenAI field name
          json_schema: {
              name: string;
              schema?: Record<string, unknown>;
              description?: string;
              strict?: boolean | null;
          };
      };

/**
 * **Chat completion request parameters**.
 *
 * - `model`: required unless client defaults provide it
 * - `max_tokens` / `max_completion_tokens`: maps to `maxOutputTokens`
 * - `reasoning_effort`: thinking level or budget
 * - `web_search`: enables Google Search grounding
 * - `tools` / `tool_choice`: function calling configuration
 * - `batch`: routes call through Batch API; shares job only with calls of equal model, config, `response_format`, `tools`
 */
export type GenaiRequest = {
    model?: string;
    messages: GenaiMessage[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    response_format?: GenaiResponseFormat;
    temperature?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    top_p?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    max_tokens?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    max_completion_tokens?: number;
    seed?: number;
    stop?: string | string[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    reasoning_effort?: GenaiReasoningEffort;
    // biome-ignore lint/style/useNamingConvention: same style as the OpenAI fields
    web_search?: boolean;
    tools?: GenaiTool[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    tool_choice?: GenaiToolChoice;
    batch?: boolean;
};

/**
 * **Thinking configuration level**.
 *
 * - Gemini 2.x: sets `thinkingBudget` (0, 512, 1024, 8192, 24576; Gemini 2.5 Pro minimum 128)
 * - other models: sets `thinkingLevel` (`LOW`, `MEDIUM`, `HIGH`)
 * - `none`/`minimal`: `LOW`; `MINIMAL` only on Gemini 3.0 to 3.6 Flash and Flash-Lite
 * - Gemma: `none`/`minimal`/`low`: `MINIMAL`; others: `HIGH` (only levels supported there)
 * - enables `includeThoughts: true` when thinking active (reasoning output returned in `reasoning`)
 */
export type GenaiReasoningEffort = 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/** Call options: `signal` for cancellation and `config` merged into Gemini configuration. */
export type GenaiCallOptions = { signal?: AbortSignal; config?: GenerateContentConfig };

/** Token counts reported by API; `outputTokens` excludes thinking tokens. */
export type GenaiUsage = { inputTokens: number | null; outputTokens: number | null; reasoningTokens: number | null };

/** Snapshot of effective request settings applied to call, excluding messages. */
export type GenaiSettings = {
    name?: string;
    model: string;
    temperature?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    top_p?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    max_tokens?: number;
    seed?: number;
    stop?: string | string[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    reasoning_effort?: GenaiReasoningEffort;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    tool_choice?: GenaiToolChoice;
    // biome-ignore lint/style/useNamingConvention: same style as the OpenAI fields
    web_search?: true;
    batch?: true;
    json?: true;
    tools?: string[];
    config?: GenerateContentConfig;
};

/**
 * **Output of successful generation**.
 *
 * - `text`: generated response text excluding thought parts
 * - `json`: parsed JSON object when `response_format` requests JSON
 * - `reasoning`: thought summaries when present
 * - `sources`: web grounding citations
 * - `toolCalls`: function calls requested by model
 * - `settings` / `attempts`: effective settings snapshot and API call count
 */
export type GenaiOutput = {
    text: string;
    json?: unknown;
    reasoning?: string;
    sources?: GenaiSource[];
    toolCalls?: GenaiToolCall[];
    model: string;
    usage: GenaiUsage;
    finishReason: string | null;
    ms: number;
    settings?: GenaiSettings;
    attempts?: number;
};

/** Web page citation from Google Search grounding. */
export type GenaiSource = { url: string; title?: string };

/**
 * **Error codes returned in `GenaiError`**.
 *
 * - `rate_limited`: HTTP 429 rate limit with optional `retryAfterMs`
 * - `timeout`: request timeout
 * - `network`: connection or network failure
 * - `http`: HTTP error status (408, 409, 425, and 5xx are retryable)
 * - `aborted`: cancelled via AbortSignal
 * - `blocked` / `truncated` / `invalid_json`: response received but unusable
 * - `limiter`: rate limit capacity or `maxWaitMs` exceeded (non-retryable; `limiterCode`, optional `cause`)
 * - `invalid_request`: malformed request or options (non-retryable)
 * - `unsupported`: requested feature unavailable (non-retryable)
 * - `unexpected`: unhandled or internal error
 */
export type GenaiErrorCode =
    | 'rate_limited'
    | 'timeout'
    | 'network'
    | 'http'
    | 'aborted'
    | 'blocked'
    | 'truncated'
    | 'invalid_json'
    | 'limiter'
    | 'invalid_request'
    | 'unsupported'
    | 'unexpected';

/**
 * **Error details for failed call**.
 *
 * - `output`: partial or unusable response data when received from API
 * - `settings` / `attempts`: effective settings and total attempt count
 * - `cause`: last provider error when call stops on `maxWaitMs` (`code: 'limiter'`, `limiterCode: 'MAX_WAIT_EXCEEDED'`)
 */
export type GenaiError = {
    code: GenaiErrorCode;
    message: string;
    retryable: boolean;
    status?: number;
    retryAfterMs?: number;
    limiterCode?: string;
    text?: string;
    model?: string;
    usage?: GenaiUsage;
    ms?: number;
    output?: GenaiOutput;
    settings?: GenaiSettings;
    attempts?: number;
    cause?: GenaiError;
};

/** Single batch item with unique identifier and request. */
export type GenaiBatchItem = { key: string; request: GenaiRequest };

/** Result for single batch item mapped by key. */
export type GenaiBatchResult = { key: string; result: Result<GenaiOutput, GenaiError> };

/**
 * **Batch job status**.
 *
 * - `phase`: `running`, `succeeded`, or `failed`
 * - `results`: array of item results in succeeded phase
 * - `error`: failure message when job fails
 */
export type GenaiBatchStatus = {
    name: string;
    state: string;
    phase: 'running' | 'succeeded' | 'failed';
    results?: GenaiBatchResult[];
    error?: string;
};

/** Options for batch job submission. */
export type GenaiBatchOptions = { signal?: AbortSignal; displayName?: string; config?: GenerateContentConfig };

/**
 * **Options for batch status checks**.
 *
 * - `keepFiles`: keeps bucket files of final job on Vertex AI, so `check` can be repeated (default `false`)
 */
export type GenaiBatchCheckOptions = { signal?: AbortSignal; keepFiles?: boolean };

/** Options for listing batch jobs; `displayName` keeps only jobs with exactly this name. */
export type GenaiBatchListOptions = { signal?: AbortSignal; displayName?: string };

/**
 * **Options for removing batch files**.
 *
 * - `keepSucceededMs`: keeps folders of succeeded jobs this long after job end (default 7 days)
 */
export type GenaiBatchRemoveOptions = { signal?: AbortSignal; keepSucceededMs?: number };

/** Batch job found by `list`; `createTime` as RFC 3339 when known. */
export type GenaiBatchJob = {
    name: string;
    displayName?: string;
    state: string;
    phase: GenaiBatchStatus['phase'];
    createTime?: string;
};

/**
 * **Batch operations interface**.
 *
 * - `maxBytes`: size limit for single batch submission
 * - `requestBytes`: calculates encoded byte size of request
 * - `submit`: creates batch job for multiple items sharing one model
 * - Vertex AI: job mixes property names of different schemas; removed from answers and tool call arguments, but model
 *   still sees them and spends tokens: one job per schema gives cleanest answers
 * - `check`: checks job status and downloads completed results; final job's bucket files removed unless `keepFiles`
 * - `cancel`: cancels active batch job; on Vertex AI also removes its bucket files, also of final job
 * - `list`: lists batch jobs without changing anything, e.g. to find job whose name was lost
 * - `removeFiles`: removes orphaned batch files from Cloud Storage
 */
export type GenaiBatch = {
    readonly maxBytes: number;
    requestBytes(request: GenaiRequest, config?: GenerateContentConfig): Result<number, GenaiError>;
    submit(
        items: readonly GenaiBatchItem[],
        options?: GenaiBatchOptions,
    ): Promise<Result<GenaiBatchStatus, GenaiError>>;
    check(name: string, options?: GenaiBatchCheckOptions): Promise<Result<GenaiBatchStatus, GenaiError>>;
    cancel(name: string, options?: { signal?: AbortSignal }): Promise<Result<void, GenaiError>>;
    /**
     * **Lists batch jobs**.
     *
     * - Vertex AI: only jobs reading `smart-genai/<id>/` input in configured bucket
     * - Developer API: all batch jobs of API key's project
     */
    list(options?: GenaiBatchListOptions): Promise<Result<GenaiBatchJob[], GenaiError>>;
    /**
     * **Removes orphaned batch folders from Cloud Storage**.
     *
     * - deletes `smart-genai/<id>/` folders not associated with running jobs
     * - only own folders (`<project>_<location>_` prefix) and legacy plain UUID folders; others never touched
     * - keeps folders of succeeded jobs within `keepSucceededMs` after job end (unknown end: kept)
     * - preserves folders with recent uploads (grace period)
     * - non-applicable for Developer API (returns `unsupported`)
     */
    removeFiles(options?: GenaiBatchRemoveOptions): Promise<Result<{ removed: number; kept: number }, GenaiError>>;
};

/**
 * **Client for Gemini Developer API and Vertex AI**.
 *
 * - `generate`: executes single request or batch call (`batch: true`)
 * - `embed`: one vector per input text from one API call (`GenaiEmbedRequest`)
 * - `decide`: evaluates typed questions over one input (`GenaiDecideRequest`, default `gemini-decision-1`); Developer API only
 * - `listModels`: retrieves available models
 * - `batch`: batch API interface
 */
export type GenaiClient = {
    readonly mode: 'developer' | 'vertex';
    readonly batch?: GenaiBatch;
    generate(request: GenaiRequest, options?: GenaiCallOptions): Promise<Result<GenaiOutput, GenaiError>>;
    embed(
        request: GenaiEmbedRequest,
        options?: { signal?: AbortSignal },
    ): Promise<Result<GenaiEmbedOutput, GenaiError>>;
    decide<const Q extends GenaiDecideQuestions>(
        request: GenaiDecideRequest<Q>,
        options?: { signal?: AbortSignal },
    ): Promise<Result<GenaiDecideOutput<Q>, GenaiError>>;
    listModels(options?: { signal?: AbortSignal }): Promise<Result<GenaiModelInfo[], GenaiError>>;
};

/**
 * **Task an embedding is made for** (Gemini `taskType`).
 *
 * - documents to search use `RETRIEVAL_DOCUMENT`; their queries `RETRIEVAL_QUERY`, `QUESTION_ANSWERING`,
 *   `FACT_VERIFICATION` or `CODE_RETRIEVAL_QUERY`
 * - `SEMANTIC_SIMILARITY`, `CLASSIFICATION` and `CLUSTERING` are symmetric: every compared text uses the same task
 */
export type GenaiEmbedTask =
    | 'RETRIEVAL_QUERY'
    | 'RETRIEVAL_DOCUMENT'
    | 'QUESTION_ANSWERING'
    | 'FACT_VERIFICATION'
    | 'CODE_RETRIEVAL_QUERY'
    | 'SEMANTIC_SIMILARITY'
    | 'CLASSIFICATION'
    | 'CLUSTERING';

/** Text to embed; `title` (e.g. section heading) only with `RETRIEVAL_DOCUMENT`. */
export type GenaiEmbedInput = string | { text: string; title?: string };

/**
 * **Embedding request**: one vector per input, in input order, from one API call.
 *
 * - `input`: 1 to 100 non-empty texts (`batchEmbedContents`); Vertex AI takes one text per call for Gemini
 *   models other than `gemini-embedding-001` (e.g. `gemini-embedding-2`)
 * - `taskType`: `gemini-embedding-2` ignores the API field, so the task and titles go into the text as the documented
 *   prefixes (`task: search result | query: …`, `title: … | text: …`); other models get `taskType` and `title`
 *   fields, where all inputs of a call share one title
 * - `dimensions`: `outputDimensionality` (Matryoshka truncation); `gemini-embedding-001` normalizes only at 3072
 */
export type GenaiEmbedRequest = {
    model: string;
    input: string | readonly GenaiEmbedInput[];
    taskType?: GenaiEmbedTask;
    dimensions?: number;
};

/** Vectors of an embedding request, in input order; `settings` (`name`, `model`) and `attempts` only from named models. */
export type GenaiEmbedOutput = {
    embeddings: number[][];
    model: string;
    ms: number;
    settings?: GenaiSettings;
    attempts?: number;
};

/** Decision question instructions: text, text part, or text part list. */
export type GenaiDecideInstructions = string | GenaiTextPart | readonly GenaiTextPart[];

/** Yes/no question (`noul`); `criteria` optionally describes what counts as true and as false. */
export type GenaiDecideNoulQuestion = {
    type: 'noul';
    instructions: GenaiDecideInstructions;
    criteria?: {
        // biome-ignore lint/style/useNamingConvention: Decisions API field name
        true_description?: string;
        // biome-ignore lint/style/useNamingConvention: Decisions API field name
        false_description?: string;
    };
};

/** Single-select question: `criteria` maps 2 to 255 option ids to descriptions (`''` allowed). */
export type GenaiDecideChoiceQuestion = {
    type: 'choice';
    instructions: GenaiDecideInstructions;
    criteria: Readonly<Record<string, string>>;
};

/** Ordinal question: `criteria` lists 2 to 255 levels, lowest first. */
export type GenaiDecideScoreQuestion = {
    type: 'score';
    instructions: GenaiDecideInstructions;
    criteria: readonly string[];
};

/** Decision question of one kind: `noul`, `choice` or `score`. */
export type GenaiDecideQuestion = GenaiDecideNoulQuestion | GenaiDecideChoiceQuestion | GenaiDecideScoreQuestion;

/** Questions of a decision request by key (`[A-Za-z0-9_-]`, 1 to 64 characters). */
export type GenaiDecideQuestions = Readonly<Record<string, GenaiDecideQuestion>>;

/**
 * **Media block of decision input in Decisions API form**: sent as given.
 *
 * - `data` (base64) or `uri`, exactly one
 * - `document`: PDF, CSV and Office/OpenDocument types; API checks the type
 * - `resolution`: only `image` and `video`; `ultra_high` only `image`
 */
export type GenaiDecideMediaPart = ({ data: string; uri?: never } | { uri: string; data?: never }) & {
    // biome-ignore lint/style/useNamingConvention: Decisions API field name
    mime_type: string;
} & (
        | { type: 'image'; resolution?: 'low' | 'medium' | 'high' | 'ultra_high' }
        | { type: 'video'; resolution?: 'low' | 'medium' | 'high' }
        | { type: 'audio' | 'document'; resolution?: never }
    );

/** Part of decision input: text, image as base64 data URL (chat form), or media block. */
export type GenaiDecideInputPart = GenaiContentPart | GenaiDecideMediaPart;

/**
 * **Decision request**: all questions evaluated over one shared input in one API call.
 *
 * - `model`: default `gemini-decision-1`; `models/` prefix accepted
 * - `input`: non-empty text or 1+ parts
 * - `questions`: 1 to 1000 questions by key
 */
export type GenaiDecideRequest<Q extends GenaiDecideQuestions = GenaiDecideQuestions> = {
    model?: string;
    input: string | readonly GenaiDecideInputPart[];
    questions: Q;
};

/** Answer to a `noul` question: `noul` is the probability of true (0.01 to 0.99). */
export type GenaiDecideNoulAnswer = { type: 'noul'; noul: number; confidence: number };

/** Answer to a `choice` question: most probable option and probabilities of all options (sum 1). */
export type GenaiDecideChoiceAnswer<C extends string = string> = {
    type: 'choice';
    choice: C;
    probabilities: Record<C, number>;
    confidence: number;
};

/**
 * **Answer to a `score` question**.
 *
 * - `score`: probability-weighted level index (e.g. `2.75`)
 * - `probabilities`, `legend`: keyed by level index as string (`'0'`, `'1'`, …); `legend` maps index to level text
 */
export type GenaiDecideScoreAnswer = {
    type: 'score';
    score: number;
    probabilities: Record<string, number>;
    legend: Record<string, string>;
    confidence: number;
};

/** Answer of any kind. */
export type GenaiDecideAnswer = GenaiDecideNoulAnswer | GenaiDecideChoiceAnswer | GenaiDecideScoreAnswer;

/** Answer type of question; choice answers typed by option ids (numeric keys as strings). */
export type GenaiDecideAnswerOf<T extends GenaiDecideQuestion> = T extends { type: 'noul' }
    ? GenaiDecideNoulAnswer
    : T extends { type: 'choice'; criteria: infer C }
      ? GenaiDecideChoiceAnswer<`${Extract<keyof C, string | number>}`>
      : GenaiDecideScoreAnswer;

/**
 * **Output of a decision request**.
 *
 * - `answers`: one answer per question key
 * - `usage`: `total_input_tokens` and `total_output_tokens` (always 0) of the response
 * - `settings` (`name`, `model`) and `attempts`: only from named models
 */
export type GenaiDecideOutput<Q extends GenaiDecideQuestions = GenaiDecideQuestions> = {
    answers: { -readonly [K in keyof Q]: GenaiDecideAnswerOf<Q[K]> };
    usage: { inputTokens: number | null; outputTokens: number | null };
    model: string;
    ms: number;
    settings?: GenaiSettings;
    attempts?: number;
};

/**
 * **Information about available Gemini model**: fields as reported by the API.
 *
 * - Developer API: all fields set where the API reports them
 * - Vertex AI: publisher models report only `id`; `actions` is `[]`, all other fields absent
 */
export type GenaiModelInfo = {
    id: string;
    displayName?: string;
    description?: string;
    inputTokenLimit?: number;
    outputTokenLimit?: number;
    /** Supported actions such as `generateContent`; always `[]` on Vertex AI. */
    actions: string[];
    thinking?: boolean;
};

/**
 * **Rate limiting rules**: configured via smart-limit buckets.
 *
 * - `concurrency`: maximum concurrent synchronous requests in flight; batch calls (`batch: true`) not capped
 * - `rps` / `rpm` / `rpd`: request counts per second, minute, or day; embed call: one request per input text
 * - `tpm` / `tpd`: token limits per minute or day
 * - `intervalMs`: minimum delay between consecutive request starts; per call
 * - `buckets`: custom smart-limit bucket instances; embed call books `requests` per input text
 */
export type GenaiLimits = {
    concurrency?: number;
    rps?: number;
    rpm?: number;
    rpd?: number;
    tpm?: number;
    tpd?: number;
    intervalMs?: number;
    buckets?: readonly Bucket[];
};

/** Rate limiter queue and retry settings. */
export type GenaiLimiterOptions = {
    maxRetries?: number;
    retryDelayMs?: number;
    maxRetryDelayMs?: number;
    /** Maximum wait per model queue for capacity, locks, or retries; `Infinity` for no wait limit. */
    maxWaitMs?: number;
};

/** Configuration spec for named generation model; `kind` optional. */
export type GenaiModelSpec = {
    kind?: 'generate';
    model: string;
    defaults?: Omit<GenaiDefaults, 'model'>;
    modelLimits?: GenaiLimits;
    charsPerToken?: number;
};

/** Defaults of named embedding model. */
export type GenaiEmbedDefaults = { taskType?: GenaiEmbedTask; dimensions?: number };

/** Configuration spec for named embedding model; top-level generation `defaults` not applied. */
export type GenaiEmbedModelSpec = {
    kind: 'embed';
    model: string;
    defaults?: GenaiEmbedDefaults;
    modelLimits?: GenaiLimits;
    charsPerToken?: number;
};

/** Configuration spec for named decision model; `model` default `gemini-decision-1`; no `defaults`. */
export type GenaiDecideModelSpec = {
    kind: 'decide';
    model?: string;
    modelLimits?: GenaiLimits;
    charsPerToken?: number;
};

/** Configuration spec of any named model kind. */
export type GenaiAnyModelSpec = GenaiModelSpec | GenaiEmbedModelSpec | GenaiDecideModelSpec;

/** Spec type of one `models` entry by its `kind`. */
type GenaiSpecOf<S> = S extends { kind: 'embed' }
    ? GenaiEmbedModelSpec
    : S extends { kind: 'decide' }
      ? GenaiDecideModelSpec
      : GenaiModelSpec;

/** Maps keys of `V` missing in `T` to `never`, others to `unknown`. */
type GenaiKnownKeys<V, T> = { [K in keyof V]: K extends keyof T ? unknown : never };

/**
 * **Key check of `models` entries**: intersected with inferred record.
 *
 * - unknown spec keys → `never`, against spec of entry `kind`
 * - one level into `defaults` and `modelLimits`; values checked by `createGenaiModels` constraint
 */
type GenaiModelsCheck<M> = {
    [N in keyof M]: M[N] extends string
        ? unknown
        : {
              [K in keyof M[N]]: K extends keyof GenaiSpecOf<M[N]>
                  ? K extends 'defaults' | 'modelLimits'
                      ? GenaiKnownKeys<M[N][K], NonNullable<GenaiSpecOf<M[N]>[K]>>
                      : unknown
                  : never;
          };
};

/** `models` of `createGenaiModels`: record of entries, or name union for generation entries only. */
type GenaiModelsEntries<M extends string | Readonly<Record<string, string | GenaiAnyModelSpec>>> = [M] extends [string]
    ? Readonly<Record<NoInfer<M> & string, string | GenaiModelSpec>>
    : M & NoInfer<GenaiModelsCheck<M>>;

/** Configuration options for `createGenaiModels`; `M`: `models` record, or name union (all generation models). */
export type GenaiModelsOptions<M extends string | Readonly<Record<string, string | GenaiAnyModelSpec>>> = {
    client?: Omit<GenaiClientOptions, 'defaults'>;
    models: GenaiModelsEntries<M>;
    defaults?: Omit<GenaiDefaults, 'model'>;
    sharedLimits?: GenaiLimits;
    limiterOptions?: GenaiLimiterOptions;
    charsPerToken?: number;
};

/** Input accepted by named model: string prompt, content parts, or message list. */
export type GenaiModelInput = string | readonly GenaiContentPart[] | readonly GenaiMessage[];

/** Call options for named model overriding configured defaults. */
export type GenaiModelOptions = {
    [K in keyof (Omit<GenaiRequest, 'model' | 'messages'> & GenaiCallOptions)]?:
        | (Omit<GenaiRequest, 'model' | 'messages'> & GenaiCallOptions)[K]
        | undefined;
};

/**
 * **Named model caller function**.
 *
 * - accepts string, content parts, or message array, plus per-call options
 * - routes calls through configured limiter queues
 * - provides `id` property and optional `batch` interface
 */
export type GenaiModel = {
    (input: GenaiModelInput, options?: GenaiModelOptions): Promise<Result<GenaiOutput, GenaiError>>;
    readonly id: string;
    readonly batch?: GenaiModelBatch;
};

/** Batch API interface for named model with fixed model identifier. */
export type GenaiModelBatch = {
    readonly maxBytes: number;
    requestBytes(request: Omit<GenaiRequest, 'model'>, config?: GenerateContentConfig): Result<number, GenaiError>;
    submit(
        items: readonly { key: string; request: Omit<GenaiRequest, 'model'> }[],
        options?: GenaiBatchOptions,
    ): Promise<Result<GenaiBatchStatus, GenaiError>>;
    check(name: string, options?: GenaiBatchCheckOptions): Promise<Result<GenaiBatchStatus, GenaiError>>;
    cancel(name: string, options?: { signal?: AbortSignal }): Promise<Result<void, GenaiError>>;
};

/** Call options for named embedding model; `undefined` keeps the default. */
export type GenaiEmbedModelOptions = {
    taskType?: GenaiEmbedTask | undefined;
    dimensions?: number | undefined;
    signal?: AbortSignal;
};

/** Named embedding model caller function: one `embed` call per input list, through limiter queue; no `batch`. */
export type GenaiEmbedModel = {
    (
        input: string | readonly GenaiEmbedInput[],
        options?: GenaiEmbedModelOptions,
    ): Promise<Result<GenaiEmbedOutput, GenaiError>>;
    readonly id: string;
};

/** Named decision model caller function: one `decide` call per request, through limiter queue; no `batch`. */
export type GenaiDecideModel = {
    <const Q extends GenaiDecideQuestions>(
        request: Omit<GenaiDecideRequest<Q>, 'model'>,
        options?: { signal?: AbortSignal },
    ): Promise<Result<GenaiDecideOutput<Q>, GenaiError>>;
    readonly id: string;
};

/** Property names reserved on `createGenaiModels` result object. */
// biome-ignore lint/complexity/noBannedTypes: keyof Object gets the methods of Object.prototype
export type GenaiReservedName = 'client' | 'listModels' | 'then' | 'toJSON' | '__proto__' | keyof Object;

/** Model function of one `models` entry by its `kind`. */
type GenaiModelOf<S> = S extends { kind: 'embed' }
    ? GenaiEmbedModel
    : S extends { kind: 'decide' }
      ? GenaiDecideModel
      : GenaiModel;

/** Model functions by name: all `GenaiModel` for name union, else per entry `kind`. */
type GenaiModelMembers<M> = [M] extends [string]
    ? Record<M & string, GenaiModel>
    : { [K in keyof M]: GenaiModelOf<M[K]> };

/** Object mapping model names to callable model functions, plus `client` and `listModels`. */
export type GenaiModels<M extends string | Readonly<Record<string, string | GenaiAnyModelSpec>>> = {
    readonly [K in Exclude<keyof GenaiModelMembers<M>, GenaiReservedName>]: GenaiModelMembers<M>[K];
} & {
    readonly client: GenaiClient;
    listModels: GenaiClient['listModels'];
};
