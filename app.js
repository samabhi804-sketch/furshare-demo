/* FurShare demo inference — exact JS port of model_v2.py features.
   Model: LightGBM JSON trees + TF-IDF/SVD + target encoding + isotonic
   calibration, exported in model.js (window.FURSHARE_MODEL). Platt calibration.
   No backend; works from file:// . */
(function (global) {
  "use strict";
  var POS = ("friendly playful loving affectionate sweet gentle happy healthy active " +
    "smart intelligent loyal calm cuddly adorable cute beautiful handsome " +
    "trained obedient quiet clean vaccinated neutered spayed dewormed").split(" ");
  var NEG = ("urgent abandoned stray rescued injured sick ill weak scared fearful " +
    "aggressive shy nervous dumped thrown street roadside drain suffering " +
    "starving malnourished disabled blind deaf paralyzed wound").split(" ");
  var KEYWORDS = ["urgent","rescued","stray","abandoned","friendly","playful",
    "vaccinated","neutered","spayed","litter","trained","apartment","indoor",
    "outdoor","guard","medical","vet","free","adopt","looking for","please","help"];
  var POSSET = {}, NEGSET = {};
  POS.forEach(function(w){POSSET[w]=1;}); NEG.forEach(function(w){NEGSET[w]=1;});

  function handcrafted(p) {
    var desc = p.Description || "", low = desc.toLowerCase();
    var words = low.match(/[a-z']+/g) || [];
    var name = (p.Name || "").trim().toLowerCase();
    var f = {};
    f.desc_len = desc.length;
    f.desc_words = words.length;
    f.desc_avg_word_len = f.desc_len / (f.desc_words + 1);
    f.desc_exclaim = (desc.match(/!/g) || []).length;
    f.desc_question = (desc.match(/\?/g) || []).length;
    var upper = 0; for (var i=0;i<desc.length;i++) if (desc[i]>="A"&&desc[i]<="Z") upper++;
    f.desc_upper_ratio = upper / Math.max(desc.length, 1);
    f.desc_digit = (desc.match(/\d/g) || []).length;
    f.desc_sentence = (desc.match(/[.!?]/g) || []).length;
    f.pos_words = words.filter(function(w){return POSSET[w];}).length;
    f.neg_words = words.filter(function(w){return NEGSET[w];}).length;
    f.sentiment = (f.pos_words - f.neg_words) / (f.desc_words + 1);
    KEYWORDS.forEach(function(kw){
      f["kw_" + kw.replace(/ /g,"_")] = low.indexOf(kw) >= 0 ? 1 : 0;
    });
    f.has_name = ["","no name yet","unnamed","no name","nan","none"].indexOf(name) >= 0 ? 0 : 1;
    f.name_len = name.length;
    f.is_free = p.Fee === 0 ? 1 : 0;
    f.log_fee = Math.log1p(Math.max(p.Fee, 0));
    f.log_age = Math.log1p(Math.max(p.Age, 0));
    f.age_group = p.Age <= 3 ? 0 : p.Age <= 12 ? 1 : p.Age <= 36 ? 2 : 3;
    f.is_puppy_kitten = p.Age <= 3 ? 1 : 0;
    f.is_senior = p.Age >= 60 ? 1 : 0;
    f.no_photo = (p.PhotoAmt || 0) === 0 ? 1 : 0;
    f.has_video = (p.VideoAmt || 0) > 0 ? 1 : 0;
    f.mixed_breed = (p.Breed2 || 0) !== 0 ? 1 : 0;
    f.health_care = (p.Vaccinated===1) + (p.Dewormed===1) + (p.Sterilized===1);
    f.not_sure_care = (p.Vaccinated===3) + (p.Dewormed===3) + (p.Sterilized===3);
    f.quantity_gt1 = p.Quantity > 1 ? 1 : 0;
    /* v3 interactions (model_v3.extra) */
    var age = Math.max(p.Age||0,0), photo = p.PhotoAmt||0;
    f.log_photo = Math.log1p(photo);
    f.photo_bin = photo===0?0:photo<=2?1:photo<=5?2:3;
    f.age_x_photo = Math.log1p(age)*Math.log1p(photo);
    f.no_photo_senior = (photo===0 && age>=36)?1:0;
    f.no_photo_adult = (photo===0 && age>12)?1:0;
    f.desc_per_photo = f.desc_words/(photo+1);
    f.fee_x_age = Math.log1p(Math.max(p.Fee||0,0))*Math.log1p(age);
    f.health_x_age = ((p.Health||1)-1)*Math.log1p(age);
    f.qty_x_photo = (p.Quantity||1)/(photo+1);
    f.mixed_x_age = f.mixed_breed*Math.log1p(age);
    f.care_x_photo = f.health_care*Math.log1p(photo);
    f.age_x_maturity = Math.log1p(age)*(p.MaturitySize||0);
    f.sterilised_x_age = (p.Sterilized===1?1:0)*Math.log1p(age);
    f.type_x_age = (p.Type===1?1:0)*Math.log1p(age);
    f.type_x_photo = (p.Type===1?1:0)*Math.log1p(photo);
    f.video_x_photo = Math.log1p(p.VideoAmt||0)*Math.log1p(photo);
    return f;
  }

  var BASE = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3",
    "MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health",
    "State","Age","Quantity","Fee","VideoAmt","PhotoAmt"];

  function featureDict(model, p) {
    var f = {};
    BASE.forEach(function(c){ f[c] = Number(p[c]) || 0; });
    var h = handcrafted(p);
    Object.keys(h).forEach(function(k){ f[k] = h[k]; });
    if (model.tfidf) {
      var vocab = model.tfidf.vocab, idf = model.tfidf.idf;
      var toks = (p.Description || "").toLowerCase().match(/[a-z0-9_]{2,}/g) || [];
      var counts = {};
      function add(term){ if (term in vocab) counts[vocab[term]] = (counts[vocab[term]]||0)+1; }
      toks.forEach(add);
      for (var i=0;i+1<toks.length;i++) add(toks[i] + " " + toks[i+1]);
      var vec = {}, norm = 0;
      Object.keys(counts).forEach(function(idx){
        var v = (1 + Math.log(counts[idx])) * idf[idx];
        vec[idx] = v; norm += v*v;
      });
      norm = Math.sqrt(norm) || 1;
      model.tfidf.svd_components.forEach(function(comp, j){
        var s = 0;
        Object.keys(vec).forEach(function(idx){ s += (vec[idx]/norm) * comp[idx]; });
        f["svd_" + j] = s;
      });
    }
    if (model.te_maps) {
      ["Breed1","Breed2","State","Color1","Gender","MaturitySize","FurLength","Health"].forEach(function(col){
        var m = model.te_maps[col] || {};
        var v = m[String(p[col])];
        f["te_" + col.toLowerCase()] = (v === undefined ? model.prior : v);
      });
      f.te_rescuerid = model.prior;       /* fresh rescuer: unseen in training */
      f.rescuer_train_count = 0;
    }
    if (model.breed_freq) {
      f.breed_freq = model.breed_freq[String(p.Breed1)] || 0;
      f.log_breed_freq = Math.log1p(f.breed_freq*10000);
      f.state_freq = (model.state_freq||{})[String(p.State)] || 0;
    }
    return f;
  }

  function treeRaw(node, x) {
    while (node.leaf_value === undefined) {
      var v = x[node.split_feature];
      var goLeft = (v === undefined || v === null || isNaN(v))
        ? node.default_left : v <= node.threshold;
      node = goLeft ? node.left_child : node.right_child;
    }
    return node.leaf_value;
  }

  function isotonic(model, p) {
    var xs = model.isotonic.x, ys = model.isotonic.y;
    if (p <= xs[0]) return ys[0];
    if (p >= xs[xs.length-1]) return ys[ys.length-1];
    for (var i=1;i<xs.length;i++) {
      if (p <= xs[i]) {
        var t = (p - xs[i-1]) / Math.max(xs[i] - xs[i-1], 1e-12);
        return ys[i-1] + t * (ys[i] - ys[i-1]);
      }
    }
    return ys[ys.length-1];
  }

  function predict(model, pet) {
    var f = featureDict(model, pet);
    var x = model.feature_names.map(function(n){ return f[n] || 0; });
    var raw = 0, counts = (model.meta && model.meta.seed_tree_counts) || [model.trees.length];
    var idx = 0;
    counts.forEach(function(c){
      var r = 0;
      for (var i=0;i<c;i++) r += treeRaw(model.trees[idx++].tree_structure, x);
      raw += 1/(1+Math.exp(-r));   /* average seed probabilities, as in OOF */
    });
    raw = raw / counts.length;
    raw = Math.log(raw/(1-raw));   /* back to logit for Platt */
    var pRaw = 1 / (1 + Math.exp(-raw));
    var p = model.platt
      ? 1 / (1 + Math.exp(-(model.platt.coef * raw + model.platt.intercept)))
      : isotonic(model, pRaw);
    return { raw: raw, p_uncalibrated: pRaw, p: p, features: f };
  }

  /* Counterfactual factors: delta in calibrated p when one input is set to a
     "typical easier-to-adopt" reference. Honest, model-based explanation. */
  function factors(model, pet) {
    var base = predict(model, pet).p;
    var refs = [
      ["Age", 3, "Age (" + pet.Age + " months)"],
      ["PhotoAmt", 4, "Photo count (" + pet.PhotoAmt + ")"],
      ["Quantity", 1, "Quantity (" + pet.Quantity + ")"],
      ["Health", 1, "Health status"],
      ["Vaccinated", 1, "Vaccination status"],
      ["Sterilized", 1, "Sterilisation status"],
      ["Type", pet.Type === 1 ? 2 : 1, pet.Type === 1 ? "Being a dog" : "Being a cat"],
      ["Fee", 0, "Adoption fee"]
    ];
    var out = [];
    refs.forEach(function(r){
      if (pet[r[0]] === r[1]) return;
      var q = Object.assign({}, pet); q[r[0]] = r[1];
      var d = base - predict(model, q).p;
      if (Math.abs(d) > 0.005) out.push({ label: r[2], delta: d });
    });
    out.sort(function(a,b){ return Math.abs(b.delta)-Math.abs(a.delta); });
    return out.slice(0, 4);
  }

  var api = { predict: predict, factors: factors, featureDict: featureDict };
  global.FurShareModel = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
