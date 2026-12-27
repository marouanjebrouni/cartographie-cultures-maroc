// Étape 5 - À coller dans l'éditeur Earth Engine (code.earthengine.google.com).
// Entrée : la table « parcelles_ee » envoyée à l'étape 4.
// Sortie : 22 fichiers CSV dans le dossier « cultures_maroc_ee » de Google Drive.
// Remplace PROJET par le nom de ton propre projet Google Cloud.
var PROJET = 'nom-de-ton-projet';
var parcelles = ee.FeatureCollection('projects/' + PROJET + '/assets/parcelles_ee');
var DOSSIER = 'cultures_maroc_ee';  // crée d'abord ce dossier dans Drive, sinon plusieurs dossiers du même nom apparaissent
var REFAIRE = [];  // vide : tout exporter. Sinon, la liste des fichiers à refaire, par exemple ['s2_2024_t10_p00']

// Une campagne va de septembre à septembre : semis d'automne, puis cultures d'été.
var DEBUT = {2024: '2023-09-01', 2025: '2024-09-01'};
var PAS = 10;   // un composite tous les 10 jours
var NB = 39;    // 39 périodes de 10 jours, soit 13 mois
var BANDES = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];

// Optique. S2_SR_HARMONIZED : Google a déjà retiré le décalage de 1000 des images récentes.
// Cloud Score+ donne une note de clarté à chaque pixel : on garde 0,60 et plus.
function sentinel2(debut, fin, zone) {
  var clarte = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
  var images = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(zone).filterDate(debut, fin)
    .linkCollection(clarte, ['cs_cdf'])
    .map(function (i) { return i.updateMask(i.select('cs_cdf').gte(0.60)).select(BANDES); });
  // Une image vide évite l'erreur « no bands » quand aucun satellite n'est passé.
  var vide = ee.Image.constant(ee.List.repeat(0, BANDES.length)).rename(BANDES).toUint16().updateMask(0);
  return images.merge(ee.ImageCollection([vide])).median();
}

// Radar. On moyenne en valeurs naturelles, pas en décibels, et on sépare les deux orbites.
// Le facteur 100 000 garde des nombres lisibles dans le CSV.
function sentinel1(debut, fin, zone) {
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

// Moyenne de chaque bande dans chaque parcelle, puis envoi vers Google Drive.
// « selectors » est indispensable : sans lui, Earth Engine n'écrit que les colonnes de la première
// parcelle. Si elle est sous un nuage à une date, cette date disparaît pour toutes les autres.
function exporter(image, table, nom, colonnes) {
  if (REFAIRE.length && REFAIRE.indexOf(nom) < 0) return;
  var t = image.reduceRegions({collection: table, reducer: ee.Reducer.mean(), scale: 10, tileScale: 4});
  Export.table.toDrive({
    collection: t.map(function (f) { return f.setGeometry(null); }), selectors: ['num', 'tampon'].concat(colonnes),
    description: nom, folder: DOSSIER, fileNamePrefix: nom, fileFormat: 'CSV'
  });
}

function deuxChiffres(k) { return (k < 10 ? '0' : '') + k; }

[2024, 2025].forEach(function (campagne) {
  [10, 0].forEach(function (tampon) {
    var entieres = parcelles.filter(ee.Filter.eq('camp', campagne)).filter(ee.Filter.eq('tampon', 0));
    var interieures = parcelles.filter(ee.Filter.eq('camp', campagne)).filter(ee.Filter.eq('tampon', 10));
    // Une parcelle trop étroite n'a pas de version rétrécie : on prend alors son contour entier.
    var etroites = ee.FeatureCollection(ee.Join.inverted().apply(entieres, interieures,
      ee.Filter.equals({leftField: 'num', rightField: 'num'})));
    var table = tampon === 10 ? interieures.merge(etroites) : entieres;
    var zone = table.geometry().bounds();
    // Trois morceaux de 13 périodes : des tâches plus courtes, plus faciles à relancer.
    [0, 13, 26].forEach(function (premier) {
      var optique = [], radar = [], colonnesOptique = [], colonnesRadar = [];
      for (var k = premier; k < premier + 13; k++) {
        var debut = ee.Date(DEBUT[campagne]).advance(k * PAS, 'day');
        var fin = debut.advance(PAS, 'day');
        var noms = BANDES.map(function (b) { return b + '_' + deuxChiffres(k); });
        var nomsRadar = ['VVa', 'VHa', 'VVd', 'VHd'].map(function (b) { return b + '_' + deuxChiffres(k); });
        optique.push(sentinel2(debut, fin, zone).rename(noms));
        radar.push(sentinel1(debut, fin, zone).rename(nomsRadar));
        colonnesOptique = colonnesOptique.concat(noms);
        colonnesRadar = colonnesRadar.concat(nomsRadar);
      }
      exporter(ee.Image.cat(optique), table, 's2_' + campagne + '_t' + tampon + '_p' + deuxChiffres(premier), colonnesOptique);
      if (tampon === 10) exporter(ee.Image.cat(radar), table, 's1_' + campagne + '_t10_p' + deuxChiffres(premier), colonnesRadar);
    });
    // AlphaEarth : une couche par année civile, 64 nombres par pixel.
    if (tampon === 10) {
      var dimensions = [];
      for (var n = 0; n < 64; n++) dimensions.push('A' + deuxChiffres(n));
      [campagne - 1, campagne].forEach(function (annee) {
        var couche = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterBounds(zone)
          .filterDate(annee + '-01-01', (annee + 1) + '-01-01').mosaic();
        exporter(couche, table, 'aef_' + campagne + '_annee' + annee, dimensions);
      });
    }
  });
});
print('Parcelles envoyées', parcelles.size());
print('Images AlphaEarth 2025', ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterBounds(parcelles.geometry().bounds()).filterDate('2025-01-01', '2026-01-01').size());
