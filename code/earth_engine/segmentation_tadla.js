// Étape 13 a - Découper le périmètre irrigué du Tadla en unités de culture.
// À coller dans l'éditeur Earth Engine. Sortie : la table « segments_tadla » (Assets).
var PROJET = 'nom-de-ton-projet';

// Limite tracée à l'œil sur l'image Sentinel-2 de 2024. Ce n'est PAS la limite officielle de l'ORMVAT.
var beniAmir = ee.Geometry.Polygon([[[-6.7812, 32.5235], [-6.756, 32.5362], [-6.708, 32.5311], [-6.66, 32.526], [-6.60, 32.5174],
  [-6.558, 32.5058], [-6.519, 32.5033], [-6.5112, 32.4577], [-6.54, 32.4476], [-6.579, 32.4375], [-6.606, 32.4198],
  [-6.636, 32.4021], [-6.669, 32.3742], [-6.708, 32.3591], [-6.756, 32.3505], [-6.753, 32.3666], [-6.726, 32.3945],
  [-6.708, 32.4172], [-6.732, 32.4274], [-6.774, 32.4476], [-6.789, 32.4603], [-6.771, 32.478]]]);
var beniMoussa = ee.Geometry.Polygon([[[-7.008, 32.2204], [-7.008, 32.2761], [-6.954, 32.2913], [-6.90, 32.309], [-6.84, 32.3166],
  [-6.78, 32.3115], [-6.732, 32.309], [-6.708, 32.3217], [-6.66, 32.3419], [-6.60, 32.3622], [-6.576, 32.3875],
  [-6.54, 32.4128], [-6.504, 32.433], [-6.456, 32.4406], [-6.414, 32.4431], [-6.36, 32.4482], [-6.336, 32.4128],
  [-6.324, 32.3824], [-6.33, 32.347], [-6.372, 32.3191], [-6.42, 32.2989], [-6.456, 32.2711], [-6.444, 32.2508],
  [-6.462, 32.2306], [-6.504, 32.2129], [-6.558, 32.2129], [-6.60, 32.2281], [-6.648, 32.2255], [-6.72, 32.2204],
  [-6.756, 32.2103], [-6.81, 32.2027], [-6.87, 32.1951], [-6.96, 32.1825], [-6.996, 32.1875]]]);
var perimetre = ee.FeatureCollection([ee.Feature(beniAmir, {secteur: 'Beni Amir'}), ee.Feature(beniMoussa, {secteur: 'Beni Moussa'})]);
var zone = perimetre.geometry();

// Onze NDVI mensuels, d'octobre 2023 à août 2024 : deux parcelles voisines cultivées différemment
// se séparent à au moins une de ces dates.
var clarte = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var mois = [];
for (var m = 0; m < 11; m++) {
  var debut = ee.Date('2023-10-01').advance(m, 'month');
  mois.push(ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(zone).filterDate(debut, debut.advance(1, 'month'))
    .linkCollection(clarte, ['cs_cdf'])
    .map(function (i) { return i.updateMask(i.select('cs_cdf').gte(0.60)).normalizedDifference(['B8', 'B4']).rename('ndvi'); })
    .median().rename('m' + m));
}
var pile = ee.Image.cat(mois).unmask(0).toFloat().setDefaultProjection('EPSG:32629', null, 10);

// SNIC fait grandir des régions depuis une grille de départ : une graine tous les 10 pixels (1 ha).
// compactness = 0 : la forme est libre, utile pour les longues bandes de Beni Moussa.
var snic = ee.Algorithms.Image.Segmentation.SNIC({image: pile, size: 10, compactness: 0, connectivity: 4, neighborhoodSize: 80});
var segments = snic.select('clusters').toInt64().clip(zone).reduceToVectors({
  geometry: zone, crs: 'EPSG:32629', scale: 10, geometryType: 'polygon', eightConnected: false,
  labelProperty: 'graine', maxPixels: 1e9, tileScale: 4
});
segments = segments.map(function (f) { return f.set('aire', f.geometry().area(1)); }).filter(ee.Filter.gte('aire', 500));

Export.table.toAsset({collection: segments.select(['aire']), description: 'segments_tadla', assetId: 'projects/' + PROJET + '/assets/segments_tadla'});
Map.centerObject(perimetre, 11);
Map.addLayer(pile.select(['m4', 'm9', 'm1']), {min: 0.1, max: 0.8}, 'NDVI février, juillet, novembre');
Map.addLayer(perimetre.style({color: 'ffff00', fillColor: '00000000', width: 2}), {}, 'périmètre');
print('Surface (ha)', zone.area(10).divide(1e4));
var fenetre = ee.Geometry.Rectangle([-6.72, 32.24, -6.66, 32.275]);
var bords = snic.select('clusters').reproject('EPSG:32629', null, 10);
var trait = bords.focalMax(1).neq(bords.focalMin(1)).selfMask();
print('URL=' + pile.select(['m4', 'm9', 'm1']).visualize({min: 0.1, max: 0.8}).blend(trait.visualize({palette: ['ffff00']}))
  .getThumbURL({region: fenetre, dimensions: 1400, format: 'png', crs: 'EPSG:32629'}));
