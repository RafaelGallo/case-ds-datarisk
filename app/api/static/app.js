document.getElementById("form-predicao").addEventListener("submit", async function(e) {
    e.preventDefault();

    const resultadoDiv = document.getElementById("resultado");
    const erroDiv      = document.getElementById("erro");

    resultadoDiv.classList.add("hidden");
    erroDiv.classList.add("hidden");

    const payload = {
        renda_anual:               parseFloat(document.getElementById("renda_anual").value),
        idade:                     parseInt(document.getElementById("idade").value),
        qtd_contratos_historico:   parseInt(document.getElementById("qtd_contratos_historico").value),
        max_atraso_previos:        parseFloat(document.getElementById("max_atraso_previos").value),
        perc_atrasos_previos:      parseFloat(document.getElementById("perc_atrasos_previos").value),
        valor_credito:             parseFloat(document.getElementById("valor_credito").value),
        qtd_parcelas_planejadas:   parseInt(document.getElementById("qtd_parcelas_planejadas").value),
    };

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        if (!response.ok) {
            throw new Error(`erro na api: ${response.status}`);
        }

        const data = await response.json();

        document.getElementById("probabilidade").textContent =
            (data.probabilidade_inadimplencia * 100).toFixed(2) + "%";

        document.getElementById("classificacao").textContent =
            data.classificacao;

        // cor dinâmica por classificação
        const cardValores = document.querySelectorAll(".card .valor");
        const cores = {
            "baixo risco":  "#27ae60",
            "médio risco":  "#f39c12",
            "alto risco":   "#e67e22",
            "crítico":      "#e74c3c",
        };

        cardValores.forEach(el => {
            el.style.color = cores[data.classificacao] || "#1a1a2e";
        });

        resultadoDiv.classList.remove("hidden");

    } catch (err) {
        erroDiv.textContent = `erro ao processar: ${err.message}`;
        erroDiv.classList.remove("hidden");
    }
});