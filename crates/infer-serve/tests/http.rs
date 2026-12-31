use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, Response, StatusCode},
};
use infer_core::{Limits, ReplicaSet, Routing};
use infer_serve::{
    Model, Template,
    lane::{Broker, Options, Supervisor},
    router,
};
use infer_testkit::{Fault, Simulator};
use serde_json::{Value, json};
use std::time::Duration;
use tokenizers::{Tokenizer, decoders::byte_fallback::ByteFallback, models::wordlevel::WordLevel};
use tower::ServiceExt;

fn app(delay: u64, fail: bool) -> (Router, Supervisor, Broker) {
    let vocab = [
        "<unk>", "<0xE4>", "<0xBD>", "<0xA0>", "<0x0A>", "<0x41>", "<0x21>", "<eos>",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, s)| (s.to_owned(), i as u32))
    .collect();
    let mut tokenizer = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".into())
            .build()
            .unwrap(),
    );
    tokenizer.with_decoder(Some(ByteFallback::new()));
    let model = Model {
        id: "demo".into(),
        tokenizer,
        eos: Some(7),
        template: Template::ChatML,
        context: 64,
    };
    let mut sim = Simulator::default();
    sim.latency = delay;
    if fail {
        sim.faults.insert(1, Fault::Reject);
    }
    for i in 1..=12 {
        sim.scripts.insert(i, vec![1, 2, 3, 4, 5, 6, 7]);
    }
    let pool = ReplicaSet::new(
        vec![sim],
        Limits {
            output: 1,
            prefix_pages: 20,
            ..Default::default()
        },
        Routing::Adaptive,
    )
    .unwrap();
    let (handle, owner) = Broker::start(
        pool,
        Options {
            channel: 1,
            ..Default::default()
        },
    )
    .unwrap();
    (router(handle.clone(), model), owner, handle)
}

async fn post(app: &Router, path: &str, body: Value) -> Response<Body> {
    app.clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}
async fn body(response: Response<Body>) -> String {
    String::from_utf8(
        to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}
async fn get(app: &Router, path: &str) -> String {
    body(
        app.clone()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await
}
fn events(s: &str) -> Vec<Value> {
    let mut lines = s.lines().filter(|x| !x.is_empty()).collect::<Vec<_>>();
    assert_eq!(lines.pop(), Some("data: [DONE]"));
    lines
        .into_iter()
        .map(|s| serde_json::from_str(s.strip_prefix("data: ").unwrap()).unwrap())
        .collect()
}

const PATH: &str = "/v1/completions";

#[tokio::test]
async fn utf8_stream_matches_nonstream_with_stop_and_cached_usage() {
    let (server, owner, _) = app(10, false);
    let mut r = json!({"model":"demo","prompt":[1,2,3,4,5],"max_tokens":8,"return_token_ids":true});
    let response = post(&server, PATH, r.clone()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let first: Value = serde_json::from_str(&body(response).await).unwrap();
    let first = &first["choices"][0];
    assert_eq!(first["finish_reason"], "stop");
    assert_eq!(first["stop_token_id"], 7);
    assert_eq!(first["text"], "你\nA!");
    r["stream"] = json!(true);
    r["stream_options"] = json!({"include_usage":true});
    let response = post(&server, PATH, r).await;
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let parts = events(&body(response).await);
    let text = parts
        .iter()
        .filter_map(|p| p["choices"][0]["text"].as_str())
        .collect::<String>();
    let tokens = parts
        .iter()
        .filter_map(|p| p["choices"][0]["token_ids"].as_array())
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(first["text"], text);
    assert_eq!(first["token_ids"], json!(tokens));
    let last = parts.last().unwrap();
    assert_eq!(parts[parts.len() - 2]["choices"][0]["stop_token_id"], 7);
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
    assert_eq!(last["usage"]["completion_tokens"], 7);
    assert_eq!(
        parts[parts.len() - 2]["choices"][0]["finish_reason"],
        "stop"
    );
    assert!(
        get(&server, "/metrics")
            .await
            .contains("deepinfer_output_tokens_total{replica=\"0\"} 12")
    );
    assert!(get(&server, "/v1/models").await.contains("demo"));
    owner.shutdown().unwrap();
}

#[tokio::test]
async fn chat_has_one_role_and_one_final_reason() {
    let (server, _owner, _) = app(0, false);
    let response=post(&server,"/v1/chat/completions",json!({"model":"demo","messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":4})).await;
    let d = events(&body(response).await);
    assert_eq!(d[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(
        d.iter()
            .filter(|x| x["choices"][0]["delta"].get("role").is_some())
            .count(),
        1
    );
    assert_eq!(d.last().unwrap()["choices"][0]["finish_reason"], "length");
    assert_eq!(
        d.iter()
            .filter_map(|x| x["choices"][0]["delta"]["content"].as_str())
            .collect::<String>(),
        "你\n"
    );
}
#[tokio::test]
async fn prompt_and_sampling_validation_precedes_queueing() {
    let (server, _owner, h) = app(0, false);
    for extra in [
        json!({"prompt":[]}),
        json!({"max_tokens":64}),
        json!({"prompt":[44]}),
        json!({"temperature":0.5}),
        json!({"foo":0}),
        json!({"stream_options":{"include_usage":true}}),
    ] {
        let mut r = json!({"model":"demo","prompt":[1]});
        for (k, v) in extra.as_object().unwrap() {
            r[k] = v.clone();
        }
        assert_eq!(
            post(&server, PATH, r).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    assert_eq!(
        post(&server, PATH, json!({"model":"no","prompt":"x"}))
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(h.stats().replicas[0].submitted, 0);
}
#[tokio::test]
async fn response_drop_before_first_byte_cancels_and_drains() {
    let (server, owner, h) = app(30_000, false);
    let res = post(
        &server,
        PATH,
        json!({"model":"demo","prompt":[3,1],"stream":true}),
    )
    .await;
    drop(res);
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.stats().aborted == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await
        }
    })
    .await
    .unwrap();
    assert_eq!(h.stats().replicas[0].leased, 0);
    let res = post(
        &server,
        PATH,
        json!({"model":"demo","prompt":"test","max_tokens":3}),
    )
    .await;
    assert!(body(res).await.contains("你"));
    owner.shutdown().unwrap();
    assert_eq!(h.stats().completed, 1);
}
#[tokio::test]
async fn a_failed_job_cannot_look_like_a_clean_stream_end() {
    let (server, _owner, _) = app(0, true);
    let result = post(
        &server,
        PATH,
        json!({"model":"demo","prompt":[1],"stream":true}),
    )
    .await;
    let d = events(&body(result).await);
    assert_eq!(d.len(), 1);
    assert_eq!(d[0]["error"]["code"], 503);
}
