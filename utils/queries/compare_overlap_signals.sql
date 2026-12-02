/*
    Comparação dos sinais dos arquivos de um mesmo poço que possuam overlap temporal.
    Verifica divergências nos timestamps compartilhados.
    Exclui as colunas class e state.

    Uso: 
    - selecionar arquivos de um mesmo poço que possuam dados no mesmo intervalo temporal (checar script check_3w_overlap.py)
    - Colocar o caminho deles e o tempo de início e fim do intervalo
*/
*/

WITH comparison AS (
    SELECT
        a.timestamp,

        a."ABER-CKGL" IS DISTINCT FROM b."ABER-CKGL" AS diff_aber_ckgl,
        a."ABER-CKP" IS DISTINCT FROM b."ABER-CKP" AS diff_aber_ckp,
        a."ESTADO-DHSV" IS DISTINCT FROM b."ESTADO-DHSV" AS diff_estado_dhsv,
        a."ESTADO-M1" IS DISTINCT FROM b."ESTADO-M1" AS diff_estado_m1,
        a."ESTADO-M2" IS DISTINCT FROM b."ESTADO-M2" AS diff_estado_m2,
        a."ESTADO-PXO" IS DISTINCT FROM b."ESTADO-PXO" AS diff_estado_pxo,
        a."ESTADO-SDV-GL" IS DISTINCT FROM b."ESTADO-SDV-GL" AS diff_estado_sdv_gl,
        a."ESTADO-SDV-P" IS DISTINCT FROM b."ESTADO-SDV-P" AS diff_estado_sdv_p,
        a."ESTADO-W1" IS DISTINCT FROM b."ESTADO-W1" AS diff_estado_w1,
        a."ESTADO-W2" IS DISTINCT FROM b."ESTADO-W2" AS diff_estado_w2,
        a."ESTADO-XO" IS DISTINCT FROM b."ESTADO-XO" AS diff_estado_xo,
        a."P-ANULAR" IS DISTINCT FROM b."P-ANULAR" AS diff_p_anular,
        a."P-JUS-BS" IS DISTINCT FROM b."P-JUS-BS" AS diff_p_jus_bs,
        a."P-JUS-CKGL" IS DISTINCT FROM b."P-JUS-CKGL" AS diff_p_jus_ckgl,
        a."P-JUS-CKP" IS DISTINCT FROM b."P-JUS-CKP" AS diff_p_jus_ckp,
        a."P-MON-CKGL" IS DISTINCT FROM b."P-MON-CKGL" AS diff_p_mon_ckgl,
        a."P-MON-CKP" IS DISTINCT FROM b."P-MON-CKP" AS diff_p_mon_ckp,
        a."P-MON-SDV-P" IS DISTINCT FROM b."P-MON-SDV-P" AS diff_p_mon_sdv_p,
        a."P-PDG" IS DISTINCT FROM b."P-PDG" AS diff_p_pdg,
        a."PT-P" IS DISTINCT FROM b."PT-P" AS diff_pt_p,
        a."P-TPT" IS DISTINCT FROM b."P-TPT" AS diff_p_tpt,
        a."QBS" IS DISTINCT FROM b."QBS" AS diff_qbs,
        a."QGL" IS DISTINCT FROM b."QGL" AS diff_qgl,
        a."T-JUS-CKP" IS DISTINCT FROM b."T-JUS-CKP" AS diff_t_jus_ckp,
        a."T-MON-CKP" IS DISTINCT FROM b."T-MON-CKP" AS diff_t_mon_ckp,
        a."T-PDG" IS DISTINCT FROM b."T-PDG" AS diff_t_pdg,
        a."T-TPT" IS DISTINCT FROM b."T-TPT" AS diff_t_tpt

    FROM read_parquet('/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/3W/0/WELL-00001_20170421090251.parquet') AS a

    INNER JOIN read_parquet('/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/3W/4/WELL-00001_20170421150000.parquet') AS b
        ON a.timestamp = b.timestamp

    WHERE a.timestamp BETWEEN
        TIMESTAMP '2017-04-21 15:00:00'
        AND TIMESTAMP '2017-04-21 15:55:29'
)

SELECT *
FROM comparison
WHERE
    diff_aber_ckgl OR
    diff_aber_ckp OR
    diff_estado_dhsv OR
    diff_estado_m1 OR
    diff_estado_m2 OR
    diff_estado_pxo OR
    diff_estado_sdv_gl OR
    diff_estado_sdv_p OR
    diff_estado_w1 OR
    diff_estado_w2 OR
    diff_estado_xo OR
    diff_p_anular OR
    diff_p_jus_bs OR
    diff_p_jus_ckgl OR
    diff_p_jus_ckp OR
    diff_p_mon_ckgl OR
    diff_p_mon_ckp OR
    diff_p_mon_sdv_p OR
    diff_p_pdg OR
    diff_pt_p OR
    diff_p_tpt OR
    diff_qbs OR
    diff_qgl OR
    diff_t_jus_ckp OR
    diff_t_mon_ckp OR
    diff_t_pdg OR
    diff_t_tpt
ORDER BY timestamp;