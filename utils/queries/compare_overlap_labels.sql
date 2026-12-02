/*
    Comparação dos labels dos arquivos de um mesmo poço que possuam overlap temporal.
    Verifica divergências nos timestamps compartilhados.

    Uso: 
    - selecionar arquivos de um mesmo poço que possuam dados no mesmo intervalo temporal (checar script check_3w_overlap.py)
    - Colocar o caminho deles e o tempo de início e fim do intervalo
*/

SELECT
    a.timestamp,
    a.class AS class_A,
    b.class AS class_B,
    a.state AS state_A,
    b.state AS state_B,
    a.class = b.class AS labels_equal
FROM read_parquet('3W/0/WELL-00001_20170421090251.parquet') AS a
INNER JOIN read_parquet('3W/4/WELL-00001_20170421150000.parquet') AS b
    ON a.timestamp = b.timestamp
WHERE a.timestamp BETWEEN
    TIMESTAMP '2017-04-21 15:00:00'
    AND TIMESTAMP '2017-04-21 15:55:29'
ORDER BY a.timestamp;