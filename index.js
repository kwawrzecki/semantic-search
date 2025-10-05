import { pipeline } from '@huggingface/transformers';

// Tablica usług do wyszukiwania
const services = [
    { name: "Opłata za psa", description: "Zapłać obowiązkową opłatę za posiadanie psa w mieście", url: "http://example.com/oplata-za-psa" },
    { name: "Rejestracja samochodu", description: "Formularz do rejestracji nowego pojazdu osobowego lub dostawczego", url: "http://example.com/rejestracja-samochodu" },
    { name: "Wniosek o dowód osobisty", description: "Złóż wniosek o wydanie lub wymianę dowodu osobistego online", url: "http://example.com/wniosek-dowod" },
    { name: "Zgłoszenie narodzin dziecka", description: "Formularz do zgłoszenia narodzin dziecka w urzędzie stanu cywilnego", url: "http://example.com/zgłoszenie-narodzin" },
    { name: "Wniosek o paszport", description: "Złóż wniosek o wydanie paszportu dla dziecka lub dorosłego", url: "http://example.com/wniosek-paszport" },
    { name: "Zgłoszenie zagubionego dokumentu", description: "Formularz do zgłoszenia utraty dowodu osobistego lub paszportu", url: "http://example.com/zgubiony-dokument" },
    { name: "Rejestracja działalności gospodarczej", description: "Wniosek online do rozpoczęcia własnej działalności gospodarczej", url: "http://example.com/rejestracja-firmy" },
    { name: "Opłata za śmieci", description: "Formularz do uiszczenia opłaty za wywóz odpadów komunalnych", url: "http://example.com/oplata-smieci" },
    { name: "Zgłoszenie budowy domu", description: "Formularz do zgłoszenia rozpoczęcia budowy budynku mieszkalnego", url: "http://example.com/zgłoszenie-budowy" },
    { name: "Wniosek o stypendium", description: "Formularz wniosku o przyznanie stypendium naukowego lub socjalnego", url: "http://example.com/wniosek-stypendium" }
];

// Cosine similarity między dwoma wektorami
function cosineSimilarity(a, b) {
    const dot = a.reduce((sum, val, i) => sum + val * b[i], 0);
    const magA = Math.sqrt(a.reduce((sum, val) => sum + val * val, 0));
    const magB = Math.sqrt(b.reduce((sum, val) => sum + val * val, 0));
    return dot / (magA * magB);
}

// Główna funkcja
async function main() {
    // Tworzymy pipeline do generowania embeddingów
    const extractor = await pipeline(
        'feature-extraction',
        'intfloat/multilingual-e5-base', {
        dtype: 'fp32' // jawnie określamy typ danych
    });

    // Generowanie embeddingów dla usług
    const itemsWithEmbeddings = [];
    for (const svc of services) {
        const text = `${svc.name} | ${svc.description}`;
        const embeddingTensor = await extractor(text, { pooling: 'mean', normalize: true });
        const embedding = embeddingTensor[0].data; // konwertujemy Tensor na Float32Array
        itemsWithEmbeddings.push({ ...svc, embedding });
    }

    // Zapytanie użytkownika
    const query = "formularz pojazd";
    const queryTensor = await extractor(query, { pooling: 'mean', normalize: true });
    const queryEmbedding = queryTensor[0].data;

    // Wyszukiwanie semantyczne
    const results = itemsWithEmbeddings
        .map(item => ({ ...item, score: cosineSimilarity(queryEmbedding, item.embedding) }))
        .sort((a, b) => b.score - a.score);

    // Wyświetlenie top 5 dopasowań
    console.log("query:", query);
    console.log("Top dopasowania:");
    results.slice(0, 5).forEach((item, i) => {
        console.log(`${i + 1}. ${item.name} \n ${item.description} (${item.url}) - score: ${item.score.toFixed(3)}`);
    });
}

main();
