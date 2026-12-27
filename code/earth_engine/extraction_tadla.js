// Étape 13 b - Les séries de chaque unité du Tadla, puis deux images pour QGIS.
// À coller dans l'éditeur Earth Engine, après « segmentation_tadla.js ».
// Crée d'abord le dossier « cultures_maroc_tadla » dans Google Drive.
var PROJET = 'nom-de-ton-projet';
var DOSSIER = 'cultures_maroc_tadla';
var ESSAI = false;  // true : montre seulement 3 unités dans la console, sans rien exporter
var FAIRE = '';     // vide : tout exporter. Sinon, une partie du nom des exports à refaire, par exemple 's2' ou 'contours'
function voulu(nom) { return !ESSAI && nom.indexOf(FAIRE) >= 0; }

// 120 000 unités qui se touchent, c'est trop pour un seul calcul. On coupe le périmètre en douze bandes, d'ouest en est.
var OUEST = -7.06, EST = -6.30, NB_BANDES = 12;
var unites = ee.FeatureCollection('projects/' + PROJET + '/assets/segments_tadla').map(function (f) {
  return f.set({num: f.get('system:index'), x: ee.List(f.geometry().centroid(10).coordinates()).get(0)});
});
function morceau(k) {
  var pas = (EST - OUEST) / NB_BANDES;
  var u = k > 0 ? unites.filter(ee.Filter.gte('x', OUEST + k * pas)) : unites;
  return k < NB_BANDES - 1 ? u.filter(ee.Filter.lt('x', OUEST + (k + 1) * pas)) : u;
}
var zone = ee.Geometry.Rectangle([OUEST, 32.10, EST, 32.60]);

var DEBUT = '2023-09-01', PAS = 10, NB = 31;  // 31 périodes de 10 jours : du 1er septembre au 6 juillet
var BANDES = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];

function sentinel2(debut, fin) {
  var clarte = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
  var images = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(zone).filterDate(debut, fin)
    .linkCollection(clarte, ['cs_cdf'])
    .map(function (i) { return i.updateMask(i.select('cs_cdf').gte(0.60)).select(BANDES); });
  var vide = ee.Image.constant(ee.List.repeat(0, BANDES.length)).rename(BANDES).toUint16().updateMask(0);
  return images.merge(ee.ImageCollection([vide])).median();
}
function sentinel1(debut, fin) {
  function lire(orbite, suffixe) {
    var images = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(zone).filterDate(debut, fin)
      .filter(ee.Filter.eq('instrumentMode', 'IW'))
      .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
      .filter(ee.Filter.eq('orbitProperties_pass', orbite)).select(['VV', 'VH'])
      .map(function (i) { return ee.Image(10).pow(i.divide(10)).toFloat(); });
    var vide = ee.Image.constant([0, 0]).rename(['VV', 'VH']).toFloat().updateMask(0);
    return images.merge(ee.ImageCollection([vide])).mean().multiply(1e5).rename(['VV' + suffixe, 'VH' + suffixe]);
  }
  return lire('ASCENDING', 'a').addBands(lire('DESCENDING', 'd'));
}
function deuxChiffres(k) { return (k < 10 ? '0' : '') + k; }

// Moyenne par unité, arrondie à l'entier : le fichier est trois fois plus léger, donc plus rapide à télécharger.
function exporter(image, nom, colonnes) {
  for (var k = 0; k < NB_BANDES; k++) {
    var fichier = nom + '_b' + deuxChiffres(k);
    if (!ESSAI && !voulu(fichier)) continue;
    var t = image.reduceRegions({collection: (ESSAI ? unites.limit(3) : morceau(k)).select(['num']), reducer: ee.Reducer.mean(), scale: 10, crs: 'EPSG:32629', tileScale: 4});
    t = t.map(function (f) {
      var v = f.toDictionary(colonnes).map(function (cle, x) { return ee.Number(x).round().toInt(); });
      return ee.Feature(null, v).set('num', f.get('num'));
    });
    if (ESSAI) { print(nom, t); return; }
    Export.table.toDrive({collection: t, selectors: ['num'].concat(colonnes), description: fichier, folder: DOSSIER, fileNamePrefix: fichier, fileFormat: 'CSV'});
  }
}

function serie(fonction, nom, premier, dernier) {
  var images = [], colonnes = [];
  for (var k = premier; k <= dernier; k++) {
    var d = ee.Date(DEBUT).advance(k * PAS, 'day');
    var image = fonction(d, d.advance(PAS, 'day'));
    var bandes = nom === 's2' ? BANDES : ['VVa', 'VHa', 'VVd', 'VHd'];
    var noms = bandes.map(function (b) { return b + '_' + deuxChiffres(k); });
    images.push(image.select(bandes, noms));
    colonnes = colonnes.concat(noms);
  }
  exporter(ee.Image.cat(images), 'tadla_' + nom + '_p' + deuxChiffres(premier), colonnes);
}
serie(sentinel2, 's2', 0, 10);
if (!ESSAI) {
  serie(sentinel2, 's2', 11, 20);
  serie(sentinel2, 's2', 21, NB - 1);
  serie(sentinel1, 's1', 0, NB - 1);
}

// AlphaEarth n'est pas exporté : le modèle de la carte n'en a pas besoin, et ces 128 bandes coûtent trois fois plus de calcul.

// La part de bâti, d'arbres et d'eau dans chaque unité (carte mondiale ESA WorldCover 2021), puis les contours seuls.
var wc = ee.ImageCollection('ESA/WorldCover/v200').first();
var parts = ee.Image.cat(wc.eq(50).rename('bati'), wc.eq(10).rename('arbres'), wc.eq(80).rename('eau'), wc.eq(60).or(wc.eq(30)).rename('nu')).multiply(100);
exporter(parts, 'tadla_occupation', ['bati', 'arbres', 'eau', 'nu']);
if (voulu('tadla_contours')) Export.table.toDrive({collection: unites.select(['num', 'aire']), description: 'tadla_contours', folder: DOSSIER, fileNamePrefix: 'tadla_contours', fileFormat: 'SHP'});

// Deux images Sentinel-2 pour QGIS : fin mars (blé vert) et mi-juillet (blé récolté, cultures d'été).
var fenetre = ee.Geometry.Rectangle([-6.80, 32.24, -6.55, 32.40]);
[['2024-03-15', '2024-04-05', 'mars'], ['2024-07-05', '2024-07-20', 'juillet']].forEach(function (x) {
  if (voulu('S2_tadla_2024_' + x[2])) Export.image.toDrive({image: sentinel2(ee.Date(x[0]), ee.Date(x[1])).select(['B2', 'B3', 'B4', 'B8', 'B11']).unmask(0).toUint16(),
    description: 'S2_tadla_2024_' + x[2], folder: DOSSIER, region: fenetre, scale: 10, crs: 'EPSG:32629', maxPixels: 1e9});
});
print('Nombre d\'unités', unites.size());
