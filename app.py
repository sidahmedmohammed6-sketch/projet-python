
import os
import io
import math
import warnings
import logging
 
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
 
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
 
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
 
MODEL_PATH    = os.getenv("MODEL_PATH",    "model.pkl")
PIPELINE_PATH = os.getenv("PIPELINE_PATH", "pipeline.pkl")
pipeline      = None
model         = None
feature_names = []
 
def load_artifacts():
    global pipeline, model, feature_names
    import joblib
    if os.path.exists(PIPELINE_PATH):
        pipeline = joblib.load(PIPELINE_PATH)
        log.info("Pipeline charge : %s", PIPELINE_PATH)
        if hasattr(pipeline, "feature_names_in_"):
            feature_names = list(pipeline.feature_names_in_)
    elif os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        log.info("Modele charge : %s", MODEL_PATH)
        if hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
    else:
        log.warning("Aucun modele trouve - mode heuristique.")
 
def heuristic_predict(row):
    score  = 0
    real   = float(row.get("Days for shipping (real)",      row.get("days_real",  3)))
    sched  = float(row.get("Days for shipment (scheduled)", row.get("days_sched", 4)))
    sm     = str(row.get("Shipping Mode",    "Standard Class"))
    ds     = str(row.get("Delivery Status",  ""))
    os_    = str(row.get("Order Status",     "COMPLETE"))
    mkt    = str(row.get("Market",           "USCA"))
    reg    = str(row.get("Order Region",     ""))
    profit = float(row.get("Order Item Profit Ratio",  0))
    disc   = float(row.get("Order Item Discount Rate", 0))
    qty    = float(row.get("Order Item Quantity",       1))
    if real > sched:    score += 35
    elif real == sched: score += 10
    if ds == "Late delivery":     score += 40
    if ds == "Shipping canceled": score += 25
    if ds == "Advance shipping":  score -= 20
    if sm == "Standard Class":    score += 15
    elif sm == "Second Class":    score += 8
    elif sm == "Same Day":        score -= 15
    elif sm == "First Class":     score -= 5
    if os_ in ("CANCELED", "SUSPECTED_FRAUD", "ON_HOLD"): score += 20
    if os_ in ("COMPLETE", "CLOSED"):                      score -= 10
    if mkt in ("Africa", "Pacific Asia"): score += 12
    if mkt == "USCA":                     score -= 8
    if reg in ("East Africa", "Southeast Asia", "Central America", "Caribbean"): score += 10
    if reg in ("West of USA", "East of USA", "Canada"):                          score -= 5
    if profit < 0:  score += 12
    if disc > 0.10: score += 8
    if qty > 5:     score += 6
    prob = min(max((score + 20) / 120, 0.03), 0.97)
    pred = 1 if prob >= 0.5 else 0
    return {"prediction": pred,
            "label": "Retard probable" if pred == 1 else "Livraison normale",
            "probability_late": round(prob, 4),
            "probability_on_time": round(1 - prob, 4),
            "source": "heuristic"}
 
def predict_one(row):
    if pipeline is not None:
        try:
            df_in = pd.DataFrame([row])
            prob  = pipeline.predict_proba(df_in)[0, 1]
            pred  = int(pipeline.predict(df_in)[0])
            return {"prediction": pred,
                    "label": "Retard probable" if pred == 1 else "Livraison normale",
                    "probability_late": round(float(prob), 4),
                    "probability_on_time": round(float(1 - prob), 4),
                    "source": "pipeline"}
        except Exception as exc:
            log.warning("Pipeline failed (%s), fallback heuristic", exc)
    return heuristic_predict(row)
 
def predict_batch(df):
    results = [predict_one(row.to_dict()) for _, row in df.iterrows()]
    df = df.copy()
    df["prediction"]          = [r["prediction"]          for r in results]
    df["label"]               = [r["label"]               for r in results]
    df["probability_late"]    = [r["probability_late"]    for r in results]
    df["probability_on_time"] = [r["probability_on_time"] for r in results]
    return df
 
# ===========================================================
# HTML — stocke dans une variable Python normale (pas de
# render_template_string pour eviter que Jinja2 casse le JS)
# ===========================================================
HTML = (
    '<!DOCTYPE html><html lang="fr"><head>'
    '<meta charset="UTF-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<title>Prediction Retard Livraison</title>'
    '<style>'
    '*{box-sizing:border-box;margin:0;padding:0}'
    'body{font-family:Segoe UI,system-ui,sans-serif;background:#f4f6f9;color:#1a1a2e;min-height:100vh}'
    'header{background:#185FA5;color:#fff;padding:1.2rem 2rem;display:flex;align-items:center;gap:.8rem}'
    'header h1{font-size:1.2rem;font-weight:600}'
    'header span{font-size:.85rem;opacity:.75}'
    '.container{max-width:900px;margin:2rem auto;padding:0 1.5rem}'
    '.tabs{display:flex;margin-bottom:1.5rem;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.08)}'
    '.tab{flex:1;padding:11px 0;border:none;background:transparent;font-size:.92rem;cursor:pointer;color:#555}'
    '.tab.active{background:#185FA5;color:#fff;font-weight:600}'
    '.card{background:#fff;border-radius:12px;padding:1.5rem;box-shadow:0 1px 6px rgba(0,0,0,.07);margin-bottom:1.2rem}'
    '.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}'
    '.grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1rem}'
    'label{font-size:.8rem;font-weight:600;color:#555;text-transform:uppercase;letter-spacing:.04em;display:block;margin-bottom:5px}'
    'select,input[type=number]{width:100%;padding:9px 11px;border:1px solid #dde3ef;border-radius:8px;font-size:.9rem;color:#1a1a2e;background:#fff;outline:none}'
    'select:focus,input:focus{border-color:#185FA5;box-shadow:0 0 0 3px rgba(24,95,165,.12)}'
    '.btn{width:100%;padding:12px;font-size:.95rem;font-weight:600;background:#185FA5;color:#fff;border:none;border-radius:9px;cursor:pointer;margin-top:.8rem}'
    '.btn:disabled{opacity:.5;cursor:default}'
    '.result{border-radius:10px;padding:1.2rem 1.4rem;margin-top:1rem;display:none}'
    '.result.late{background:#FCEBEB;border:1px solid #F7C1C1}'
    '.result.ok{background:#EAF3DE;border:1px solid #C0DD97}'
    '.result-title{font-weight:700;font-size:1.05rem;margin-bottom:.4rem}'
    '.result.late .result-title{color:#A32D2D}'
    '.result.ok .result-title{color:#3B6D11}'
    '.prob-bar-bg{height:8px;border-radius:4px;background:#e0e0e0;overflow:hidden;margin:.5rem 0 .2rem}'
    '.prob-bar{height:100%;border-radius:4px}'
    '.prob-text{font-size:.82rem;color:#555;display:flex;justify-content:space-between}'
    '.stitle{font-size:.78rem;font-weight:700;color:#888;text-transform:uppercase;letter-spacing:.05em;margin-bottom:.8rem}'
    '.upload-zone{border:2px dashed #c5cfe0;border-radius:10px;padding:2rem;text-align:center;cursor:pointer;margin-bottom:1rem}'
    '.upload-zone:hover{background:#f0f5ff;border-color:#185FA5}'
    'table{width:100%;border-collapse:collapse;font-size:.83rem}'
    'th{padding:7px 10px;background:#f4f6f9;color:#555;text-align:left;font-weight:600}'
    'td{padding:7px 10px;border-bottom:1px solid #eef0f5}'
    '.pill{display:inline-flex;padding:2px 9px;border-radius:10px;font-size:.75rem;font-weight:700}'
    '.pill.late{background:#FCEBEB;color:#A32D2D}'
    '.pill.ok{background:#EAF3DE;color:#3B6D11}'
    '.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin:.8rem 0}'
    '.stat{background:#f4f6f9;border-radius:8px;padding:.8rem;text-align:center}'
    '.stat .n{font-size:1.6rem;font-weight:700;color:#185FA5}'
    '.stat .l{font-size:.75rem;color:#777;margin-top:2px}'
    '.dl-btn{display:inline-flex;align-items:center;gap:6px;padding:8px 14px;font-size:.82rem;border:1px solid #c5cfe0;border-radius:8px;background:#fff;color:#333;cursor:pointer;margin-top:.8rem}'
    '#spinner{display:none;margin:.5rem auto;width:24px;height:24px;border:3px solid #dde3ef;border-top:3px solid #185FA5;border-radius:50%;animation:spin .8s linear infinite}'
    '@keyframes spin{to{transform:rotate(360deg)}}'
    '@media(max-width:600px){.grid,.grid3{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}}'
    '</style></head><body>'
    '<header>'
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
    '<rect x="2" y="7" width="20" height="14" rx="2"/>'
    '<path d="M16 7V5a4 4 0 0 0-8 0v2"/>'
    '<line x1="12" y1="12" x2="12" y2="16"/>'
    '<line x1="10" y1="14" x2="14" y2="14"/>'
    '</svg>'
    '<div><h1>Prediction du Retard de Livraison</h1>'
    '<span>DataCo Smart Supply Chain - Projet 9</span></div>'
    '</header>'
    '<div class="container">'
    '<div class="tabs">'
    '<button class="tab active" onclick="showTab(0)">Test individuel</button>'
    '<button class="tab" onclick="showTab(1)">Test par fichier</button>'
    '</div>'
 
    # ── Panneau individuel ──
    '<div id="p0">'
    '<div class="card"><p class="stitle">Expedition &amp; Commande</p>'
    '<div class="grid">'
    '<div><label>Mode expedition</label>'
    '<select id="v_sm"><option>Standard Class</option><option>First Class</option><option>Second Class</option><option>Same Day</option></select></div>'
    '<div><label>Statut commande</label>'
    '<select id="v_os"><option>COMPLETE</option><option>PENDING</option><option>PENDING_PAYMENT</option>'
    '<option>PROCESSING</option><option>CLOSED</option><option>CANCELED</option>'
    '<option>ON_HOLD</option><option>PAYMENT_REVIEW</option><option>SUSPECTED_FRAUD</option></select></div>'
    '</div>'
    '<div class="grid3" style="margin-top:1rem">'
    '<div><label>Jours reels</label><input type="number" id="v_dr" value="3" min="0" max="10"></div>'
    '<div><label>Jours prevus</label><input type="number" id="v_ds" value="4" min="0" max="7"></div>'
    '<div><label>Quantite</label><input type="number" id="v_qty" value="2" min="1" max="99"></div>'
    '</div></div>'
 
    '<div class="card"><p class="stitle">Client &amp; Geographie</p>'
    '<div class="grid3">'
    '<div><label>Marche</label>'
    '<select id="v_mkt"><option>USCA</option><option>Europe</option><option>LATAM</option><option>Pacific Asia</option><option>Africa</option></select></div>'
    '<div><label>Segment</label>'
    '<select id="v_seg"><option>Consumer</option><option>Corporate</option><option>Home Office</option></select></div>'
    '<div><label>Region</label>'
    '<select id="v_reg">'
    '<option>West of USA</option><option>East of USA</option><option>Western Europe</option>'
    '<option>South America</option><option>Central America</option><option>Southern Europe</option>'
    '<option>Southeast Asia</option><option>Eastern Asia</option><option>East Africa</option>'
    '<option>West Africa</option><option>North Africa</option><option>Canada</option>'
    '<option>Caribbean</option><option>Eastern Europe</option><option>Central Africa</option>'
    '</select></div>'
    '</div></div>'
 
    '<div class="card"><p class="stitle">Produit &amp; Finances</p>'
    '<div class="grid3">'
    '<div><label>Departement</label>'
    '<select id="v_dep"><option>Fan Shop</option><option>Apparel</option><option>Golf</option>'
    '<option>Fitness</option><option>Outdoors</option><option>Technology</option><option>Footwear</option></select></div>'
    '<div><label>Ratio profit</label><input type="number" id="v_pr" value="0.18" step="0.01" min="-1" max="1"></div>'
    '<div><label>Taux remise</label><input type="number" id="v_disc" value="0.05" step="0.01" min="0" max="1"></div>'
    '</div>'
    '<div class="grid" style="margin-top:1rem">'
    '<div><label>Montant total ($)</label><input type="number" id="v_tot" value="150" min="0"></div>'
    '<div><label>Prix produit ($)</label><input type="number" id="v_pp" value="89" min="0"></div>'
    '</div>'
    '<div class="grid" style="margin-top:1rem">'
    '<div><label>Type paiement</label>'
    '<select id="v_pay"><option>PAYMENT</option><option>DEBIT</option><option>TRANSFER</option><option>CASH</option></select></div>'
    '<div><label>Statut livraison</label>'
    '<select id="v_ds2"><option>Shipping on time</option><option>Late delivery</option>'
    '<option>Advance shipping</option><option>Shipping canceled</option></select></div>'
    '</div></div>'
 
    '<button class="btn" id="pred-btn" onclick="doPrediction()">Predire le risque de retard</button>'
    '<div id="spinner"></div>'
    '<div id="result-box" class="result"></div>'
    '</div>'
 
    # ── Panneau fichier ──
    '<div id="p1" style="display:none">'
    '<div class="card"><p class="stitle">Importer un fichier</p>'
    '<div class="upload-zone" id="drop-zone">'
    '<input type="file" id="file-inp" accept=".csv,.xlsx,.xls" style="display:none">'
    '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#aaa" stroke-width="1.5">'
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>'
    '</svg>'
    '<p>Glissez votre CSV ou Excel ici, ou cliquez pour parcourir</p>'
    '</div>'
    '<p style="font-size:.78rem;color:#999">Colonnes : Shipping Mode, Days for shipping (real), Market, Order Status...</p>'
    '</div>'
    '<div id="file-result"></div>'
    '</div>'
 
    '</div>'  # fin .container
 
    '<script>'
    'function showTab(i){'
    '  document.getElementById("p0").style.display=i===0?"":"none";'
    '  document.getElementById("p1").style.display=i===1?"":"none";'
    '  document.querySelectorAll(".tab").forEach(function(el,j){el.className="tab"+(j===i?" active":"");});'
    '}'
 
    'function gv(id){'
    '  var el=document.getElementById(id);'
    '  if(!el){console.error("Champ introuvable: "+id);return 0;}'
    '  return el.tagName==="SELECT"?el.value:(parseFloat(el.value)||0);'
    '}'
 
    'function getPayload(){'
    '  return {'
    '    "Days for shipping (real)":gv("v_dr"),'
    '    "Days for shipment (scheduled)":gv("v_ds"),'
    '    "Shipping Mode":gv("v_sm"),'
    '    "Order Status":gv("v_os"),'
    '    "Order Item Quantity":gv("v_qty"),'
    '    "Market":gv("v_mkt"),'
    '    "Customer Segment":gv("v_seg"),'
    '    "Order Region":gv("v_reg"),'
    '    "Department Name":gv("v_dep"),'
    '    "Order Item Profit Ratio":gv("v_pr"),'
    '    "Order Item Discount Rate":gv("v_disc"),'
    '    "Order Item Total":gv("v_tot"),'
    '    "Product Price":gv("v_pp"),'
    '    "Type":gv("v_pay"),'
    '    "Delivery Status":gv("v_ds2")'
    '  };'
    '}'
 
    'async function doPrediction(){'
    '  var btn=document.getElementById("pred-btn");'
    '  var spin=document.getElementById("spinner");'
    '  var box=document.getElementById("result-box");'
    '  btn.disabled=true; spin.style.display="block"; box.style.display="none";'
    '  try{'
    '    var payload=getPayload();'
    '    console.log("Payload:",JSON.stringify(payload));'
    '    var r=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});'
    '    var d=await r.json();'
    '    if(d.error)throw new Error(d.error);'
    '    var late=d.prediction===1;'
    '    var pct=Math.round(d.probability_late*100);'
    '    box.className="result "+(late?"late":"ok");'
    '    box.innerHTML='
    '      "<div class=\\"result-title\\">"+(late?"Retard probable":"Livraison normale")+"</div>"'
    '      +"<div class=\\"prob-bar-bg\\"><div class=\\"prob-bar\\" style=\\"width:"+pct+"%;background:"+(late?"#E24B4A":"#639922")+"\\"></div></div>"'
    '      +"<div class=\\"prob-text\\"><span>Probabilite de retard</span><strong>"+pct+"%</strong></div>"'
    '      +"<div style=\\"font-size:.8rem;color:#888;margin-top:.5rem\\">Source : "+d.source+"</div>";'
    '    box.style.display="block";'
    '  }catch(e){alert("Erreur : "+e.message);}'
    '  finally{btn.disabled=false;spin.style.display="none";}'
    '}'
 
    'document.getElementById("drop-zone").addEventListener("click",function(){document.getElementById("file-inp").click();});'
    'document.getElementById("file-inp").addEventListener("change",function(e){if(e.target.files[0])doUpload(e.target.files[0]);});'
    'document.getElementById("drop-zone").addEventListener("dragover",function(e){e.preventDefault();});'
    'document.getElementById("drop-zone").addEventListener("drop",function(e){e.preventDefault();if(e.dataTransfer.files[0])doUpload(e.dataTransfer.files[0]);});'
 
    'async function doUpload(file){'
    '  var container=document.getElementById("file-result");'
    '  container.innerHTML="<p style=\\"text-align:center;padding:1rem;color:#777\\">Analyse en cours...</p>";'
    '  var form=new FormData(); form.append("file",file);'
    '  try{'
    '    var r=await fetch("/predict_batch",{method:"POST",body:form});'
    '    var d=await r.json();'
    '    if(d.error)throw new Error(d.error);'
    '    var rows=(d.preview||[]).map(function(row){'
    '      var late=row.prediction===1;'
    '      return "<tr><td>"+(row["Customer Fname"]||row["Order Id"]||"-")+"</td>"'
    '        +"<td>"+(row["Shipping Mode"]||"-")+"</td>"'
    '        +"<td>"+(row["Market"]||"-")+"</td>"'
    '        +"<td><strong>"+Math.round(row.probability_late*100)+"%</strong></td>"'
    '        +"<td><span class=\\"pill "+(late?"late":"ok")+"\\">"+row.label+"</span></td></tr>";'
    '    }).join("");'
    '    container.innerHTML='
    '      "<div class=\\"card\\">"'
    '      +"<p class=\\"stitle\\">"+file.name+" - "+d.total+" commandes</p>"'
    '      +"<div class=\\"stats\\">"'
    '        +"<div class=\\"stat\\"><div class=\\"n\\">"+d.total+"</div><div class=\\"l\\">Commandes</div></div>"'
    '        +"<div class=\\"stat\\"><div class=\\"n\\" style=\\"color:#A32D2D\\">"+d.late_count+"</div><div class=\\"l\\">Retards</div></div>"'
    '        +"<div class=\\"stat\\"><div class=\\"n\\">"+Math.round(d.avg_probability_late*100)+"%</div><div class=\\"l\\">Prob. moy.</div></div>"'
    '      +"</div>"'
    '      +"<div style=\\"overflow-x:auto\\"><table><thead><tr><th>Client/ID</th><th>Mode</th><th>Marche</th><th>Proba</th><th>Prediction</th></tr></thead><tbody>"+rows+"</tbody></table></div>"'
    '      +(d.total>50?"<p style=\\"font-size:.75rem;color:#999\\">Apercu 50 premieres lignes.</p>":"")'
    '      +"<button class=\\"dl-btn\\" onclick=\\"dlCSV()\\">Telecharger CSV</button>"'
    '      +"</div>";'
    '    window._batch=d.results;'
    '  }catch(err){container.innerHTML="<p style=\\"color:#A32D2D;padding:1rem\\">Erreur : "+err.message+"</p>";}'
    '}'
 
    'function dlCSV(){'
    '  if(!window._batch)return;'
    '  var h="index,probability_late,probability_on_time,prediction,label\\n";'
    '  var b=window._batch.map(function(r,i){return (i+1)+","+r.probability_late+","+r.probability_on_time+","+r.prediction+","+r.label;}).join("\\n");'
    '  var blob=new Blob(["\\uFEFF"+h+b],{type:"text/csv;charset=utf-8;"});'
    '  var url=URL.createObjectURL(blob);'
    '  var a=document.createElement("a"); a.href=url; a.download="predictions.csv"; a.click();'
    '  URL.revokeObjectURL(url);'
    '}'
    '</script>'
    '</body></html>'
)
 
@app.route("/")
def index():
    return make_response(HTML, 200, {"Content-Type": "text/html; charset=utf-8"})
 
@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": pipeline is not None or model is not None})
 
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "Corps JSON vide"}), 400
        return jsonify(predict_one(data))
    except Exception as exc:
        log.exception("Erreur /predict")
        return jsonify({"error": str(exc)}), 500
 
@app.route("/predict_batch", methods=["POST"])
def predict_batch_route():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier (champ 'file')"}), 400
    f        = request.files["file"]
    filename = f.filename.lower()
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(f.read()), encoding="latin-1")
        elif filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(f.read()),
                               engine="openpyxl" if filename.endswith(".xlsx") else "xlrd")
        else:
            return jsonify({"error": "Format non supporte (CSV, XLSX, XLS)"}), 400
        df_r         = predict_batch(df)
        results_list = df_r[["prediction","label","probability_late","probability_on_time"]].to_dict(orient="records")
        preview_cols = ["Customer Fname","Order Id","Shipping Mode","Market","prediction","label","probability_late"]
        available    = [c for c in preview_cols if c in df_r.columns]
        late_count   = int((df_r["prediction"] == 1).sum())
        return jsonify({
            "total": len(df_r), "late_count": late_count,
            "on_time_count": len(df_r) - late_count,
            "avg_probability_late": round(float(df_r["probability_late"].mean()), 4),
            "preview": df_r[available].head(50).to_dict(orient="records"),
            "results": results_list,
        })
    except Exception as exc:
        log.exception("Erreur /predict_batch")
        return jsonify({"error": str(exc)}), 500
 
if __name__ == "__main__":
    load_artifacts()
    port  = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    log.info("Demarrage sur http://0.0.0.0:%d (debug=%s)", port, debug)
    app.run(host="0.0.0.0", port=port, debug=debug)