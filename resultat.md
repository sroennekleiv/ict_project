# Kort analyse av HTM-resultatene

python -u ImdbHTM.py \
  --optuna-search \
  --trials 25 \
  --epochs 10 \
  --metrics-dir classification_metrics/copy2 \
  2>&1 | tee -a optuna_copy2.log

python -u ImdbHTM.py \
--epochs 10 \
--metrics-dir classification_metrics/copy2 \
2>&1 | tee -a optuna_copy2.log

## Datagrunnlag

Analysen omfatter seks Optuna-databaser og de relevante loggfilene for Copy 1 og Copy 2, med og uten negasjon. Databasene inneholder til sammen 507 fullførte forsøk, to mislykkede forsøk og ett forsøk som fortsatt står som `RUNNING`.

Nøyaktighetene er valideringsresultater fra siste epoke. De er derfor ikke endelige resultater på det offisielle IMDB-testsettet.

Kjøringene i `clause_output/without_negation/` behandles som forsøk uten negasjon. `optuna_output_woneg.log` behandles som Copy 2, i tråd med opplysningen fra prosjektet. Selve loggene inneholder ikke verdien til `append_negated`, så denne klassifiseringen bygger på organiseringen og navngivingen av filene.

## Oversikt over databasefilene

| Modell og søk | Fullførte forsøk | Median | Beste nøyaktighet | Beste konfigurasjon |
|---|---:|---:|---:|---|
| Copy 1, felles søk | 25 | 78,60 % | 81,72 % | T=147, s=25,45, L=18, A=625 |
| Copy 1, s-søk | 25 | 79,80 % | 80,66 % | s=7,86 |
| Copy 1, T-søk | 50 | 77,93 % | 80,46 % | T=102 |
| Copy 2, literalbudsjett | 25 | 76,96 % | 86,20 % | L=35 |
| Copy 2, OR-alternativer | 25 | 80,98 % | **86,72 %** | A=265 |
| Copy 2, s-søk i hovedstudien | 25 | 69,52 % | 85,34 % | s=23,96 |
| Copy 2, separat s-studie | 17 | 62,14 % | 86,20 % | s=28,35 |
| Copy 2, separat s-database | 25 | 67,90 % | 85,64 % | s=26,25 |
| Copy 2, T-søk i hovedstudien | 25 | 82,40 % | 85,46 % | T=263 |
| Copy 2, separat T-database | 25 | 82,46 % | 85,80 % | T=215 |
| Copy 3, felles søk | 25 | 65,88 % | 86,48 % | T=2557, s=22,21, L=42, A=270 |
| Copy 3, literalbudsjett | 25 | 59,10 % | 83,06 % | L=13 |
| Copy 4, felles søk | 25 | 50,22 % | 73,84 % | T=536, s=16,77, L=11, A=104 |

Her betyr `L` literalbudsjett og `A` antall OR-alternativer.

## Copy 2 med negasjon

To loggfiler i `clause_output/2_copies/` dokumenterer til sammen 50 felles søkeforsøk der alle fire hyperparameterne ble endret samtidig.

| Logg | Forsøk | Gjennomsnitt | Median | Beste |
|---|---:|---:|---:|---:|
| `optuna_output.log` | 25 | 67,58 % | 75,90 % | 82,64 % |
| `optuna_output_1.log` | 25 | 75,65 % | 78,70 % | 84,94 % |
| Samlet | 50 | 71,61 % | 76,44 % | **84,94 %** |

Det beste dokumenterte resultatet med negasjon kom fra trial 90 i `optuna_output_1.log`.

| Trial | T | s | Literalbudsjett | OR-alternativer | Nøyaktighet |
|---:|---:|---:|---:|---:|---:|
| 90 | 135 | 28,32 | 47 | 226 | **84,94 %** |
| 80 | 110 | 22,18 | 39 | 207 | 84,88 % |
| 76 | 108 | 18,14 | 46 | 264 | 83,82 % |
| 70 | 247 | 26,15 | 44 | 207 | 83,60 % |
| 67 | 192 | 24,13 | 46 | 142 | 82,16 % |

Den nyere kjøringen i `optuna_output_1.log` har både høyere gjennomsnitt, median og maksimum enn den tidligere kjøringen. Resultatene varierer likevel mye mellom konfigurasjonene, og den laveste nøyaktigheten i den nyere kjøringen var 53,68 %.

## Copy 2 uten negasjon

Copy 2 uten negasjon består av `optuna_output_woneg.log` og `optuna_output_woneg_copy2.log`. De inneholder til sammen 50 forsøk.

| Logg | Forsøk | Gjennomsnitt | Median | Beste |
|---|---:|---:|---:|---:|
| `optuna_output_woneg.log` | 25 | 67,49 % | 69,12 % | **86,24 %** |
| `optuna_output_woneg_copy2.log` | 25 | 64,46 % | 60,60 % | 86,08 % |
| Samlet | 50 | 65,97 % | 67,90 % | **86,24 %** |

Det beste resultatet uten negasjon kom fra trial 18 i `optuna_output_woneg.log`.

| Trial | T | s | Literalbudsjett | OR-alternativer | Nøyaktighet |
|---:|---:|---:|---:|---:|---:|
| 18 | 812 | 19,74 | 47 | 617 | **86,24 %** |
| 45 | 127 | 21,94 | 34 | 236 | 86,08 % |

Forsøkene uten negasjon oppnådde et høyere maksimum enn de dokumenterte felles forsøkene med negasjon. Medianen var derimot 8,54 prosentpoeng lavere, 67,90 % mot 76,44 %. I disse kjøringene ga negasjon dermed et mer robust resultat på tvers av konfigurasjonene, mens den beste enkeltkonfigurasjonen ble funnet uten negasjon.

Denne forskjellen kan ikke alene tilskrives negasjon. Forsøkene brukte forskjellige hyperparameterforslag og er ikke parvise kjøringer med identiske konfigurasjoner og tilfeldige seed.

## Copy 1 uten negasjon

`optuna_output_woneg_1copy.log` inneholder 25 forsøk med én kopi uten negasjon.

| Forsøk | Gjennomsnitt | Median | Beste | Beste konfigurasjon |
|---:|---:|---:|---:|---|
| 25 | 76,71 % | 78,64 % | 82,18 % | T=117, s=10,29, L=44, A=604 |

Copy 1 uten negasjon hadde lavere toppresultat enn Copy 2 uten negasjon, men en vesentlig høyere median. Det viser at Copy 1 var mer stabil i akkurat disse kjøringene.

## Separate hyperparametere for Copy 2

De separate søkene varierer én hyperparameter om gangen. De felles søkene er ikke inkludert i disse resultatene.

- OR-alternativer ga det høyeste database-resultatet på 86,72 % ved 265 alternativer. Medianen var 80,98 %.
- Literalbudsjettet ga 86,20 % ved L=35, men medianen på 76,96 % viser større variasjon.
- T-søkene var de mest stabile. De to datasettene hadde medianer på 82,40 % og 82,46 %, med beste resultat på 85,80 % ved T=215.
- s-søkene var mest følsomme. De beste resultatene lå mellom 85,34 % og 86,20 %, men medianene lå mellom 62,14 % og 69,52 %.

Resultatene tyder på at høye enkeltresultater kan finnes for flere hyperparametere, men at T ga den jevneste ytelsen i de separate søkene.

## Sammenligning av antall kopier

- Copy 1 oppnådde maksimalt 81,72 % i det felles søket og hadde en median på 78,60 %.
- Copy 2 oppnådde de høyeste samlede resultatene, inkludert 86,72 % i søket over OR-alternativer.
- Copy 3 oppnådde 86,48 %, men medianen i det felles søket var bare 65,88 %.
- Copy 4 presterte svakest med en median på 50,22 % og maksimum på 73,84 %.

Copy 2 ga den beste kombinasjonen av høyt maksimum og relativt sterke resultater i de separate søkene. Copy 3 kunne nå omtrent samme toppnivå, men var mindre stabil. Fire kopier ga ingen forbedring i de lagrede forsøkene.

## Samlet konklusjon

Det høyeste lagrede valideringsresultatet var 86,72 % for Copy 2 med 265 OR-alternativer. Copy 2 uten negasjon nådde 86,24 %, mens Copy 3 nådde 86,48 %. Maksimum alene gir likevel et ufullstendig bilde. Medianene viser at Copy 2 med negasjon var mer robust enn Copy 2 uten negasjon i de dokumenterte felles søkene, og at Copy 3 og Copy 4 hadde betydelig større risiko for svake konfigurasjoner.

Den mest forsvarlige hovedkonklusjonen er at Copy 2 var det sterkeste oppsettet i disse forsøkene. Effekten av negasjon bør undersøkes videre med parvise kjøringer der alle øvrige parametere, datasplitt og seed holdes identiske.

## Viktige forbehold

1. Resultatene er valideringsnøyaktighet fra siste epoke, ikke testnøyaktighet.
2. Flere studier og forsøksoppsett er lagret i samme database.
3. Noen Optuna-studier ble gjenbrukt, slik at rapportert `best_trial` kan stamme fra en tidligere kjøring.
4. `append_negated`, antall kopier, seed og programversjon er ikke lagret eksplisitt i de eldre trial-resultatene.
5. Klassifiseringen av `without_negation` bygger på filplassering og filnavn, i tillegg til prosjektets opplysning om at `optuna_output_woneg.log` er Copy 2.
6. Forsøkene er ikke uavhengige repetisjoner av identiske konfigurasjoner. Forskjeller i maksimum og median dokumenterer de observerte kjøringene, men beviser ikke en generell effekt.
