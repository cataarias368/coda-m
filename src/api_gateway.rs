use axum::{routing::{get, post}, Router, Json, response::{Html, IntoResponse, Response}};
use std::net::SocketAddr;
use serde_json::{json, Value};
use axum::http::{header, StatusCode};

pub const TOTAL_MODULES: usize = 75;
pub const SYSTEM_VERSION: &str = "0.75.0";
pub const SYSTEM_CODENAME: &str = "Coda Matrix Visual AI — Cognitive Graph Compiler";

pub fn system_status() -> String {
    format!("Coda Matrix v{} - {} Modulos", SYSTEM_VERSION, TOTAL_MODULES)
}

pub fn module_registry() -> Vec<&'static str> {
    vec!["holographic_codec", "fourier_engine", "hdc_engine", "web_harvester", "project_builder", "cognitive_engine", "pdf_ingestor", "web_crawler"]
}

pub async fn start_http_server() {
    // 1. Inicializar memoria HDC y cargar conocimiento previo
    crate::hdc_engine::init_engine();
    
    // 2. Ingerir PDFs locales si existen en la carpeta 'pdfs_to_learn'
    crate::pdf_ingestor::PdfIngestor::ingest_folder();

    // 3. Activar recolectores web en segundo plano (asíncronos)
    tokio::spawn(crate::web_harvester::start_harvesting()); // Wikipedia
    tokio::spawn(crate::web_crawler::start_crawling());     // GitHub
    
    println!("[CLI] Iniciando servidor en 127.0.0.1:9090...");

    let app = Router::new()
        .route("/", get(root_handler))
        .route("/api/health", get(health_check))
        .route("/api/status", get(get_status))
        .route("/infer", post(handle_infer));

    let addr = SocketAddr::from(([127, 0, 0, 1], 9090));
    println!("[API] Servidor escuchando en http://127.0.0.1:9090");
    println!("[API] El motor está aprendiendo automáticamente de Wikipedia y GitHub.");

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn root_handler() -> impl IntoResponse {
    let html = r#"<!DOCTYPE html><html lang="es"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Coda Matrix DevOps</title><style>body{margin:0;font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;background:#212121;color:#ececec;display:flex;height:100vh}.sidebar{width:260px;background:#171717;padding:10px;box-sizing:border-box;border-right:1px solid #333}.main{flex-grow:1;display:flex;flex-direction:column;align-items:center;justify-content:center}.chat-box{width:100%;max-width:800px;flex-grow:1;overflow-y:auto;padding:20px;box-sizing:border-box}.msg{margin-bottom:20px;line-height:1.5}.msg.user{text-align:right}.msg.user span{background:#2a2a2a;padding:10px 15px;border-radius:20px;display:inline-block}.msg.ai span{color:#ececec}.input-area{width:100%;max-width:800px;padding:20px;display:flex}.input-area input{flex-grow:1;background:#2f2f2f;border:1px solid #444;color:#fff;padding:15px;border-radius:8px;outline:none}.input-area button{background:#fff;color:#000;border:none;padding:0 20px;margin-left:10px;border-radius:8px;font-weight:bold;cursor:pointer}</style></head><body><div class="sidebar"><div style="color:#888;font-size:12px">Coda Matrix v0.74.0<br>Autonomous Agent<br><br>Aprendiendo de:<br>🌐 Wikipedia<br>🐙 GitHub<br>📄 PDFs Locales</div></div><div class="main"><div class="chat-box" id="chat"><div class="msg ai"><span>Hola. Soy Coda Matrix. Estoy aprendiendo de internet en tiempo real. Pídeme: 'Crea un proyecto web' o hazme una pregunta técnica.</span></div></div><div class="input-area"><input type="text" id="prompt" placeholder="Escribe tu petición..." onkeypress="handle(event)"><button onclick="send()">➤</button></div></div><script>function addMsg(cls,txt){let d=document.createElement('div');d.className='msg '+cls;d.innerHTML='<span>'+txt.replace(/\n/g,'<br>')+'</span>';document.getElementById('chat').appendChild(d);document.getElementById('chat').scrollTop=99999}async function send(){let p=document.getElementById('prompt').value;if(!p)return;document.getElementById('prompt').value='';addMsg('user',p);try{const res=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})});const contentType=res.headers.get('Content-Type');if(contentType.includes('application/zip')){const blob=await res.blob();const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='coda_project.zip';a.click();addMsg('ai','He razonado el plan, compuesto el código, parcheado errores y descargado el proyecto .zip a tu PC.')}else{const txt=await res.text();addMsg('ai',txt)}}catch(e){addMsg('ai','Error de red.')}}function handle(e){if(e.key==='Enter')send()}</script></body></html>"#;
    Html(html.to_string())
}

async fn health_check() -> impl IntoResponse {
    Json(json!({ "status": "online", "modules": TOTAL_MODULES }))
}

async fn get_status() -> impl IntoResponse {
    Json(json!({ "status": system_status(), "modules": module_registry() }))
}

async fn handle_infer(Json(payload): Json<Value>) -> Response {
    let prompt = payload.get("prompt").and_then(|p| p.as_str()).unwrap_or("");
    
    // El cerebro procesa y devuelve Texto o un .zip
    match crate::cognitive_engine::CognitiveEngine::think_and_execute(prompt).await {
        crate::cognitive_engine::CognitiveResult::Text(t) => {
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/plain")
                .body(axum::body::Body::from(t))
                .unwrap()
        }
        crate::cognitive_engine::CognitiveResult::Zip(bytes) => {
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/zip")
                .header(header::CONTENT_DISPOSITION, "attachment; filename=\"coda_project.zip\"")
                .body(axum::body::Body::from(bytes))
                .unwrap()
        }
    }
}