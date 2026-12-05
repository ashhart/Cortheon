//! Exercise the HTTP behavior shared with flash_forge.client.TensorFoldClient.
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use cortheon_rs::client::{CallSpec, Endpoint, Stats};
use cortheon_rs::timeline::Timeline;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

type Replies = Vec<(StatusCode, Value)>;
type Requests = Arc<Mutex<Vec<Value>>>;

#[derive(Clone)]
struct Server {
    replies: Arc<Mutex<VecDeque<(StatusCode, Value)>>>,
    requests: Requests,
}

async fn reply(State(server): State<Server>, Json(body): Json<Value>) -> Response {
    let streaming = body["stream"] == true;
    server.requests.lock().unwrap().push(body);
    let (status, data) = server
        .replies
        .lock()
        .unwrap()
        .pop_front()
        .expect("unexpected request");
    if status != StatusCode::OK || !streaming {
        return (status, Json(data)).into_response();
    }
    let choice = &data["choices"][0];
    let delta =
        json!({"choices":[{"delta":choice["message"],"finish_reason":choice["finish_reason"]}]});
    let usage = json!({"choices":[], "usage":data["usage"]});
    format!("data: {delta}\n\ndata: {usage}\n\ndata: [DONE]\n\n").into_response()
}

async fn server(models: Value, replies: Replies) -> (String, Requests) {
    let requests = Requests::default();
    let state = Server {
        replies: Arc::new(Mutex::new(replies.into())),
        requests: requests.clone(),
    };
    let app = Router::new()
        .route(
            "/v1/models",
            get(move || async move { Json(json!({"data": models})) }),
        )
        .route("/v1/chat/completions", post(reply))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}/v1"), requests)
}

fn completion(content: &str, reasoning: &str, finish: &str, tokens: i64) -> (StatusCode, Value) {
    (
        StatusCode::OK,
        json!({
            "choices":[{"message":{"content":content, "reasoning_content":reasoning},"finish_reason":finish}],
            "usage":{"prompt_tokens":4,"completion_tokens":tokens,
                     "completion_tokens_details":{"reasoning_tokens":if reasoning.is_empty() { 0 } else { tokens }}}
        }),
    )
}

#[tokio::test]
async fn probes_context_and_thinking_controls_for_the_selected_model() {
    let (url, _) = server(
        json!([
            {"id":"other"},
            {"id":"repo/Inkling-2-mini","context_length":0,"meta":{"n_ctx":4096}},
            {"id":"native","capabilities":{"reasoning_optional":false,"thinking_budget":true},
             "reasoning":{"supported_efforts":["minimal","medium"]}}
        ]),
        vec![],
    )
    .await;
    let ep = Endpoint::connect(&url, Some("repo/Inkling-2-mini"), None, false, 3., 1)
        .await
        .unwrap();
    assert!(Endpoint::connect(&url, Some("absent"), None, false, 3., 1)
        .await
        .is_err());
    let mut spec = CallSpec {
        max_tokens: 400,
        thinking_budget: Some(1810),
        ..Default::default()
    };
    let payload = ep.build_payload(&spec);
    assert_eq!(ep.caps.context_length, 4096);
    assert_eq!(payload["max_tokens"], 2048);
    assert_eq!(payload["reasoning_effort"], "medium");
    spec.max_tokens = 1;
    assert_eq!(ep.build_payload(&spec)["max_tokens"], 1);
    let native = Endpoint::connect(&url, Some("native"), None, false, 3., 1)
        .await
        .unwrap();
    spec.enable_thinking = false;
    spec.stop = Some(vec!["DONE".into()]);
    let fast = native.build_payload(&spec);
    assert_eq!(fast["thinking_budget"], 0);
    assert_eq!(fast["reasoning_effort"], "minimal");
    assert_eq!(fast["stop"], json!(["DONE"]));
}

#[tokio::test]
async fn optional_fields_fall_back_in_order_and_rejections_persist() {
    let (url, requests) = server(
        json!([{"id":"generic"}]),
        vec![
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                json!("response_format unsupported"),
            ),
            (
                StatusCode::BAD_REQUEST,
                json!("chat_template_kwargs unsupported"),
            ),
            completion("7", "", "stop", 1),
            completion("8", "", "stop", 1),
        ],
    )
    .await;
    let ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    let spec = CallSpec {
        enable_thinking: false,
        json_schema: Some(json!({"type":"object"})),
        ..Default::default()
    };
    let tl = Timeline::new();
    let stats = Stats::default();
    assert_eq!(
        ep.complete(&spec, "one", &tl, &stats, None).await.content,
        "7"
    );
    assert_eq!(
        ep.complete(&spec, "two", &tl, &stats, None).await.content,
        "8"
    );
    let bodies = requests.lock().unwrap();
    assert!(bodies[0]["response_format"].is_object());
    assert_eq!(bodies[0]["chat_template_kwargs"]["enable_thinking"], false);
    assert!(bodies[1]["response_format"].is_null());
    assert!(bodies[1]["chat_template_kwargs"].is_object());
    assert!(bodies[2]["chat_template_kwargs"].is_null());
    assert!(bodies[3]["response_format"].is_object());
    assert!(bodies[3]["chat_template_kwargs"].is_null());
    assert_eq!(stats.snapshot()["calls"], 2);
}

#[tokio::test]
async fn recovers_reasoning_only_length_in_json_and_streaming_modes() {
    for streaming in [false, true] {
        let (url, requests) = server(
            json!([{"id":"unknown"}]),
            vec![
                completion("", "notes", "length", 40),
                completion("7", "", "stop", 2),
                completion("", "scratch", "length", 55),
                completion("8", "", "stop", 1),
            ],
        )
        .await;
        let ep = Endpoint::connect(&url, None, None, streaming, 3., 1)
            .await
            .unwrap();
        let spec = CallSpec {
            messages: vec![("user".into(), "question".into())],
            seed: Some(101),
            thinking_budget: Some(300),
            max_tokens: 100,
            ..Default::default()
        };
        let stats = Stats::default();
        let tl = Timeline::new();
        let first = ep.complete(&spec, "sample", &tl, &stats, None).await;
        assert_eq!(
            (
                first.content.as_str(),
                first.reasoning.as_str(),
                first.completion_tokens
            ),
            ("7", "notes", 42)
        );
        let second = ep.complete(&spec, "sample", &tl, &stats, None).await;
        assert_eq!(
            (second.content.as_str(), second.reasoning_tokens),
            ("8", 55)
        );
        let bodies = requests.lock().unwrap();
        assert_eq!(bodies[0]["max_tokens"], 100);
        assert_eq!(bodies[1]["max_tokens"], 6144);
        assert_eq!(bodies[2]["max_tokens"], 6144);
        assert_eq!(bodies[2]["reasoning_effort"], "low");
        assert_eq!(bodies[3]["max_tokens"], 2048);
        assert_eq!(bodies[3]["temperature"], 0.3);
        assert_eq!(bodies[3]["seed"], 101);
        assert_eq!(bodies[3]["chat_template_kwargs"]["enable_thinking"], false);
        assert!(bodies[3]["messages"][0]["content"]
            .as_str()
            .unwrap()
            .ends_with("Scratchpad excerpt:\nscratch"));
        assert_eq!(stats.snapshot()["calls"], 4);
        assert_eq!(stats.snapshot()["completion_tokens"], 98);
        assert_eq!(tl.events().iter().filter(|e| e.ev == "req_end").count(), 4);
    }
}

#[tokio::test]
async fn fast_route_retries_once_and_an_explicit_budget_keeps_one_attempt() {
    let (url, requests) = server(
        json!([{
            "id":"native","capabilities":{"thinking_budget":true,"reasoning_optional":false}
        }]),
        vec![
            completion("", "notes", "length", 3),
            completion("7", "", "stop", 2),
            completion("", "notes", "length", 3),
        ],
    )
    .await;
    let mut ep = Endpoint::connect(&url, None, None, true, 3., 1)
        .await
        .unwrap();
    let spec = CallSpec {
        enable_thinking: false,
        max_tokens: 64,
        ..Default::default()
    };
    let stats = Stats::default();
    let tl = Timeline::new();
    let recovered = ep.complete(&spec, "fast", &tl, &stats, None).await;
    assert_eq!(recovered.content, "7");
    ep.max_tokens = Some(12);
    let fixed = ep.complete(&spec, "fixed", &tl, &stats, None).await;
    assert_eq!(fixed.finish_reason, "length");
    let bodies = requests.lock().unwrap();
    assert_eq!(
        bodies
            .iter()
            .map(|v| v["max_tokens"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [64, 1024, 12]
    );
}

#[tokio::test]
async fn fallback_surfaces_the_last_error_and_never_silently_drops_explicit_controls() {
    let (url, requests) = server(
        json!([{"id":"generic"}]),
        vec![
            (StatusCode::BAD_REQUEST, json!("original")),
            (StatusCode::SERVICE_UNAVAILABLE, json!("server is busy")),
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                json!("required setting rejected"),
            ),
        ],
    )
    .await;
    let mut ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    let spec = CallSpec {
        enable_thinking: false,
        ..Default::default()
    };
    let tl = Timeline::new();
    let stats = Stats::default();
    let failure = ep.complete(&spec, "default", &tl, &stats, None).await;
    assert!(failure
        .raw_error
        .unwrap()
        .contains("HTTP 503: \"server is busy\""));
    ep.sampling = r#"{"chat_template_kwargs":{"reasoning_effort":"low"}}"#
        .parse()
        .unwrap();
    let failure = ep.complete(&spec, "fixed", &tl, &stats, None).await;
    assert!(failure.raw_error.unwrap().contains("HTTP 422"));
    assert_eq!(requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn buffered_requests_and_results_match_the_upstream_python_client() {
    let models = json!([{"id":"ds41-flash","meta":{"n_ctx":32768}}]);
    let replies = vec![
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            json!("response_format unsupported"),
        ),
        (
            StatusCode::BAD_REQUEST,
            json!("reasoning effort unsupported"),
        ),
        completion("", "some work", "length", 12),
        completion("ANSWER: 7", "", "stop", 3),
    ];
    let (rust_url, rust_requests) = server(models.clone(), replies.clone()).await;
    let (python_url, python_requests) = server(models, replies).await;
    let ep = Endpoint::connect(&rust_url, None, None, false, 4., 1)
        .await
        .unwrap();
    let spec = CallSpec {
        messages: vec![("user".into(), "question".into())],
        seed: Some(101),
        thinking_budget: Some(900),
        max_tokens: 2500,
        json_schema: Some(json!({"type":"object"})),
        ..Default::default()
    };
    let stats = Stats::default();
    let rust = ep
        .complete(&spec, "a", &Timeline::new(), &stats, None)
        .await;
    assert!(rust.ok());

    let script = r#"
import asyncio, json, sys
from flash_forge.client import CallSpec, TensorFoldClient
async def main():
    async with TensorFoldClient(base_url=sys.argv[1]) as client:
        result = await client.complete(CallSpec(
            messages=[{"role":"user","content":"question"}], seed=101,
            thinking_budget=900, max_tokens=2500, json_schema={"type":"object"}))
        assert result.ok, result.raw_error
        print(json.dumps([result.content, result.reasoning, result.finish_reason,
                          result.completion_tokens, result.prompt_tokens, result.reasoning_tokens,
                          client.stats_dict()]))
asyncio.run(main())
"#;
    let checkout = std::env::var_os("CORTHEON_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .to_owned()
        });
    let python = std::env::var_os("CORTHEON_PYTHON").unwrap_or_else(|| "python3".into());
    let output = tokio::process::Command::new(python)
        .current_dir(checkout)
        .args(["-c", script, &python_url])
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let reference: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        *rust_requests.lock().unwrap(),
        *python_requests.lock().unwrap()
    );
    assert_eq!(
        reference,
        json!([
            rust.content,
            rust.reasoning,
            rust.finish_reason,
            rust.completion_tokens,
            rust.prompt_tokens,
            rust.reasoning_tokens,
            stats.snapshot()
        ])
    );
}

fn dual_control_model() -> Value {
    json!([{"id":"native","capabilities":{"thinking_switch":true,"reasoning_optional":false},
            "reasoning":{"supported_efforts":["none"]}}])
}

#[tokio::test]
async fn named_rejections_disable_only_the_unsupported_thinking_control() {
    for (bad, good) in [
        ("reasoning_effort", "chat_template_kwargs"),
        ("chat_template_kwargs", "reasoning_effort"),
    ] {
        let (url, requests) = server(
            dual_control_model(),
            vec![
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    json!({"detail":[{"type":"extra_forbidden",
                "loc":["body",bad],"msg":"Extra inputs are not permitted","input":good}]}),
                ),
                completion("7", "", "stop", 1),
                completion("8", "", "stop", 1),
            ],
        )
        .await;
        let ep = Endpoint::connect(&url, None, None, false, 3., 1)
            .await
            .unwrap();
        let spec = CallSpec {
            enable_thinking: false,
            ..Default::default()
        };
        for expected in ["7", "8"] {
            let result = ep
                .complete(&spec, "sample", &Timeline::new(), &Stats::default(), None)
                .await;
            assert_eq!(result.content, expected);
        }
        let bodies = requests.lock().unwrap();
        assert!(!bodies[0][bad].is_null() && !bodies[0][good].is_null());
        for body in &bodies[1..] {
            assert!(body[bad].is_null());
            assert_eq!(body[good], bodies[0][good]);
        }
    }
}

#[tokio::test]
async fn opaque_errors_probe_independently_without_poisoning_later_requests() {
    let (url, requests) = server(
        dual_control_model(),
        vec![
            (StatusCode::BAD_REQUEST, json!("bad request")),
            (StatusCode::BAD_REQUEST, json!("bad request")),
            completion("7", "", "stop", 1),
            completion("8", "", "stop", 1),
        ],
    )
    .await;
    let ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    let spec = CallSpec {
        enable_thinking: false,
        ..Default::default()
    };
    for expected in ["7", "8"] {
        assert_eq!(
            ep.complete(&spec, "sample", &Timeline::new(), &Stats::default(), None)
                .await
                .content,
            expected
        );
    }
    let bodies = requests.lock().unwrap();
    assert!(bodies[1]["chat_template_kwargs"].is_null());
    assert_eq!(bodies[1]["reasoning_effort"], "none");
    assert_eq!(bodies[2]["chat_template_kwargs"]["enable_thinking"], false);
    assert!(bodies[2]["reasoning_effort"].is_null());
    assert_eq!(bodies[3], bodies[0]);
}

#[tokio::test]
async fn preserves_explicit_control_while_retrying_the_independent_automatic_control() {
    let (url, requests) = server(
        dual_control_model(),
        vec![
            (
                StatusCode::BAD_REQUEST,
                json!({"error":{"code":"unsupported_parameter","param":"chat_template_kwargs"}}),
            ),
            completion("7", "", "stop", 1),
        ],
    )
    .await;
    let mut ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    ep.sampling = r#"{"reasoning_effort":"low"}"#.parse().unwrap();
    let spec = CallSpec {
        enable_thinking: false,
        ..Default::default()
    };
    assert_eq!(
        ep.complete(&spec, "sample", &Timeline::new(), &Stats::default(), None)
            .await
            .content,
        "7"
    );
    let bodies = requests.lock().unwrap();
    assert_eq!(bodies[1]["reasoning_effort"], "low");
    assert!(bodies[1]["chat_template_kwargs"].is_null());
}

#[tokio::test]
async fn generic_server_can_capture_output_without_llama_cpp_extensions() {
    let (url, requests) = server(json!([{"id":"generic"}]), vec![
        (StatusCode::BAD_REQUEST, json!({"error":{"message":"Unrecognized request argument supplied: return_tokens"}})),
        completion("hello", "work", "stop", 2), completion("again", "", "stop", 1),
    ]).await;
    let mut ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    ep.capture_output = true;
    let tl = Timeline::new();
    let stats = Stats::default();
    for expected in ["hello", "again"] {
        assert_eq!(
            ep.complete(&CallSpec::default(), "capture", &tl, &stats, None)
                .await
                .content,
            expected
        );
    }
    let bodies = requests.lock().unwrap();
    assert_eq!(bodies[0]["return_tokens"], true);
    assert_eq!(bodies[0]["verbose"], true);
    for request in &bodies[1..] {
        assert!(request["return_tokens"].is_null() && request["verbose"].is_null());
        assert_eq!(request["logprobs"], true);
        assert_eq!(request["top_logprobs"], 1);
    }
    let capture: Value = serde_json::from_str(
        &tl.events()
            .into_iter()
            .find(|e| e.ev == "req_output")
            .unwrap()
            .note,
    )
    .unwrap();
    assert_eq!(capture["prior_request_bodies"], json!([bodies[0]]));
    assert_eq!(capture["request_body"], bodies[1]);
    assert_eq!(capture["content"], "hello");
    assert_eq!(capture["reasoning"], "work");
    assert!(capture["generated_token_ids"].is_null() && capture["token_id_source"].is_null());
    assert_eq!(capture["server_usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn qwen4_detection_effort_mapping_and_conflict_avoidance() {
    use cortheon_rs::client::{is_qwen4_model, looks_like_reasoning_model};
    for (id, reasoner, qwen4) in [
        ("Qwen/Qwen4-35B-A3B", true, true),
        ("Qwen/Qwen4-35B-A3B-FP8", true, true),
        ("qwen4-35b-a3b", true, true),
        ("qwen_4_35b", true, true),
        ("Qwen/Qwen3-32B", true, false),
        ("qwen40-base", false, false),
        ("gemma-4-12b-qat", true, false),
        ("local/bonsai-2-27b", true, false),
        ("llama3.2:latest", false, false),
    ] {
        assert_eq!(looks_like_reasoning_model(id), reasoner, "{id}");
        assert_eq!(is_qwen4_model(id), qwen4, "{id}");
    }

    let (url, requests) = server(
        json!([{"id":"Qwen/Qwen4-35B-A3B-FP8","owned_by":"vllm-frontend-rs","max_model_len":32768}]),
        vec![
            completion("ANSWER: 42", "short thought", "stop", 12),
            completion("ANSWER: 42", "deeper thought", "stop", 20),
            completion("42", "", "stop", 3),
            completion("", "long scratchpad", "length", 40),
            completion("42", "", "stop", 3),
        ],
    )
    .await;
    let mut ep = Endpoint::connect(&url, None, None, false, 5., 1)
        .await
        .unwrap();
    let tl = Timeline::new();
    let stats = Stats::default();

    // Standard thinking budgets: <=1200 -> "low", >1200 -> "high" (never "medium")
    let low_spec = CallSpec {
        messages: vec![("user".into(), "q".into())],
        max_tokens: 2500,
        thinking_budget: Some(700),
        ..Default::default()
    };
    let high_spec = CallSpec {
        messages: vec![("user".into(), "q".into())],
        max_tokens: 8192,
        thinking_budget: Some(1500),
        ..Default::default()
    };
    assert_eq!(
        ep.complete(&low_spec, "low", &tl, &stats, None)
            .await
            .content,
        "ANSWER: 42"
    );
    assert_eq!(
        ep.complete(&high_spec, "high", &tl, &stats, None)
            .await
            .content,
        "ANSWER: 42"
    );

    // Qwen4 sampling options (presence_penalty, repetition_penalty, preserve_thinking, xhigh)
    ep.sampling = r#"{"presence_penalty":0.0,"repetition_penalty":1.0,"chat_template_kwargs":{"preserve_thinking":false,"reasoning_effort":"xhigh"}}"#
        .parse()
        .unwrap();
    // Internal non-thinking call must NOT inherit conflicting reasoning_effort="xhigh"
    let fast_spec = CallSpec {
        messages: vec![("user".into(), "q".into())],
        max_tokens: 64,
        enable_thinking: false,
        ..Default::default()
    };
    assert_eq!(
        ep.complete(&fast_spec, "fast", &tl, &stats, None)
            .await
            .content,
        "42"
    );

    // Recovery commit pass must also omit conflicting reasoning_effort="xhigh"
    let rec_res = ep.complete(&high_spec, "rec", &tl, &stats, None).await;
    assert_eq!(rec_res.content, "42");

    let bodies = requests.lock().unwrap();
    assert_eq!(bodies.len(), 5);
    assert_eq!(bodies[0]["reasoning_effort"], "low");
    assert_eq!(bodies[0]["max_tokens"], 6144);
    assert_eq!(bodies[1]["reasoning_effort"], "high");
    assert_eq!(bodies[1]["max_tokens"], 8192);
    assert_eq!(bodies[2]["chat_template_kwargs"]["enable_thinking"], false);
    assert_eq!(
        bodies[2]["chat_template_kwargs"]["preserve_thinking"],
        false
    );
    assert!(bodies[2]["chat_template_kwargs"]["reasoning_effort"].is_null());
    assert!(bodies[2]["reasoning_effort"].is_null());
    assert_eq!(bodies[2]["presence_penalty"], 0.0);
    assert_eq!(bodies[2]["repetition_penalty"], 1.0);
    assert_eq!(
        bodies[3]["chat_template_kwargs"]["reasoning_effort"],
        "xhigh"
    );
    assert_eq!(bodies[4]["chat_template_kwargs"]["enable_thinking"], false);
    assert!(bodies[4]["chat_template_kwargs"]["reasoning_effort"].is_null());
    assert!(bodies[4]["reasoning_effort"].is_null());
}

#[tokio::test]
async fn qwen4_effort_value_rejection_does_not_poison_valid_efforts() {
    let (url, requests) = server(
        json!([{"id":"generic-qwen4-alias"}]),
        vec![
            (
                StatusCode::BAD_REQUEST,
                json!({"error":{"message":"unsupported Qwen4 reasoning_effort \"medium\"; expected xhigh, high, low, or off","type":"BadRequestError","param":"chat_template_kwargs","code":400}}),
            ),
            completion("7", "thinking", "stop", 5),
            completion("8", "thinking", "stop", 5),
        ],
    )
    .await;
    let ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    let tl = Timeline::new();
    let stats = Stats::default();
    let bad = CallSpec {
        messages: vec![("user".into(), "q".into())],
        reasoning_effort: Some("medium".into()),
        thinking_budget: Some(1500),
        ..Default::default()
    };
    let good = CallSpec {
        messages: vec![("user".into(), "q".into())],
        thinking_budget: Some(700),
        ..Default::default()
    };
    // First call triggers reasoning detection only after reply, so force medium via observed reasoning:
    // Use a model id matching generic reasoner whose backend rejects "medium".
    let (url2, reqs2) = server(
        json!([{"id":"deepseek-r1-custom"}]),
        vec![
            (
                StatusCode::BAD_REQUEST,
                json!({"error":{"message":"unsupported Qwen4 reasoning_effort \"medium\"; expected xhigh, high, low, or off","type":"BadRequestError","param":"chat_template_kwargs","code":400}}),
            ),
            completion("7", "thinking", "stop", 5),
            completion("8", "thinking", "stop", 5),
        ],
    )
    .await;
    let ep2 = Endpoint::connect(&url2, None, None, false, 3., 1)
        .await
        .unwrap();
    assert_eq!(
        ep2.complete(&bad, "a", &tl, &stats, None).await.content,
        "7"
    );
    assert_eq!(
        ep2.complete(&good, "b", &tl, &stats, None).await.content,
        "8"
    );
    let bodies = reqs2.lock().unwrap();
    assert_eq!(bodies[0]["reasoning_effort"], "medium");
    assert!(bodies[1]["reasoning_effort"].is_null());
    // Subsequent valid "low" effort must still be sent (not poisoned)!
    assert_eq!(bodies[2]["reasoning_effort"], "low");
    drop((ep, requests, url));
}

#[tokio::test]
async fn llamacpp_reasoning_budget_tokens_and_fallback_headroom() {
    let (url, requests) = server(
        json!([{"id":"qwen3.5-9b","owned_by":"llamacpp","capabilities":{"completion_chat":true},"meta":{"n_ctx":32768}}]),
        vec![
            completion("34", "17*2", "stop", 5),
            (
                StatusCode::BAD_REQUEST,
                json!({"error":"unknown reasoning_budget_tokens"}),
            ),
            completion("34", "17*2", "stop", 5),
            completion("34", "17*2", "stop", 5),
        ],
    )
    .await;
    let ep = Endpoint::connect(&url, None, None, false, 3., 1)
        .await
        .unwrap();
    assert!(!ep.caps.is_tensorfold);
    assert!(ep.caps.is_llamacpp);
    let spec = CallSpec {
        messages: vec![("user".into(), "17*2".into())],
        max_tokens: 300,
        thinking_budget: Some(32),
        json_schema: Some(json!({"type":"integer"})),
        ..Default::default()
    };
    let tl = Timeline::new();
    let stats = Stats::default();
    assert_eq!(
        ep.complete(&spec, "ok", &tl, &stats, None).await.content,
        "34"
    );
    assert_eq!(
        ep.complete(&spec, "fb", &tl, &stats, None).await.content,
        "34"
    );
    assert_eq!(
        ep.complete(&spec, "next", &tl, &stats, None).await.content,
        "34"
    );
    let bodies = requests.lock().unwrap();
    // First call uses native llama.cpp hard cap without 6144 headroom inflation
    assert_eq!(bodies[0]["reasoning_budget_tokens"], 32);
    assert_eq!(bodies[0]["max_tokens"], 300);
    assert!(bodies[0]["cortheon"].is_null());
    // Rejected budget restores 6144 headroom immediately while preserving response_format
    assert!(bodies[2]["reasoning_budget_tokens"].is_null());
    assert_eq!(bodies[2]["max_tokens"], 6144);
    assert!(bodies[2]["response_format"].is_object());
    // Persists rejection on subsequent calls
    assert_eq!(bodies[3], bodies[2]);
}

#[tokio::test]
async fn model_alias_selection_and_non_tensorfold_capabilities() {
    let (url, _) = server(
        json!([
            {"id":"model-a","owned_by":"llamacpp","capabilities":["completion","tools"]},
            {"id":"model-b","owned_by":"llamacpp","aliases":["model-b-alias"],"capabilities":{"completion_chat":true}},
            {"id":"model-c","owned_by":"vllm-frontend-rs","alias":"qwen4-alias"}
        ]),
        vec![],
    )
    .await;
    let b = Endpoint::connect(&url, Some("model-b-alias"), None, false, 3., 1)
        .await
        .unwrap();
    assert_eq!(b.caps.model_id, "model-b");
    assert!(!b.caps.is_tensorfold);
    let c = Endpoint::connect(&url, Some("qwen4-alias"), None, false, 3., 1)
        .await
        .unwrap();
    assert_eq!(c.caps.model_id, "model-c");
    let err = Endpoint::connect(&url, Some("typo"), None, false, 3., 1)
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(
        err.contains("typo") && err.contains("model-a") && err.contains("model-b-alias"),
        "{err}"
    );
}

#[test]
fn loopback_url_detection_matches_upstream() {
    use cortheon_rs::client::is_loopback_url;
    for (url, expected) in [
        ("http://127.0.0.1:8000/v1", true),
        ("http://127.1.2.3:8080/v1", true),
        ("HTTP://LocalHost:8080/v1", true),
        ("http://[::1]:8080/v1", true),
        ("http://[::ffff:127.0.0.1]/v1", true),
        ("http://[::ffff:10.0.0.1]/v1", false),
        ("https://api.example.com/v1", false),
        ("http://10.0.0.1:8080/v1", false),
        ("http://0.0.0.0/v1", false),
        ("http://[::]/v1", false),
        ("http://localhost.example.com/v1", false),
        ("", false),
    ] {
        assert_eq!(is_loopback_url(url), expected, "{url}");
    }
}

#[tokio::test]
async fn empty_reasoning_content_falls_back_to_reasoning_field() {
    let (url, _) = server(
        json!([{"id":"Qwen/Qwen4-35B-A3B-FP8"}]),
        vec![
            (
                StatusCode::OK,
                json!({
                    "choices":[{"message":{"content":"42","reasoning_content":"","reasoning":"from reasoning field"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":4,"completion_tokens":5}
                }),
            ),
            (
                StatusCode::OK,
                json!({
                    "choices":[{"message":{"content":"42","reasoning_content":"","reasoning":"streamed reasoning"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":4,"completion_tokens":5}
                }),
            ),
        ],
    )
    .await;
    for streaming in [false, true] {
        let ep = Endpoint::connect(&url, None, None, streaming, 3., 1)
            .await
            .unwrap();
        let res = ep
            .complete(
                &CallSpec::default(),
                "r",
                &Timeline::new(),
                &Stats::default(),
                None,
            )
            .await;
        assert_eq!(res.content, "42");
        assert!(
            res.reasoning == "from reasoning field" || res.reasoning == "streamed reasoning",
            "{:?}",
            res.reasoning
        );
    }
}
