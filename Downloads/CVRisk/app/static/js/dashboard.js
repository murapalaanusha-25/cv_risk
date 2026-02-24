// Chart.js script to show 7-day trends of RMSSD, SDNN, PNN50
document.addEventListener('DOMContentLoaded', function () {
    const ctx = document.getElementById('trendChart').getContext('2d');
    if (!ctx) return;

    const trendChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: last7days, // Array from backend
            datasets: [
                {
                    label: 'RMSSD',
                    data: rmssdData,
                    borderColor: '#007bff',
                    fill: false,
                    tension: 0.3
                },
                {
                    label: 'SDNN',
                    data: sdnnData,
                    borderColor: '#28a745',
                    fill: false,
                    tension: 0.3
                },
                {
                    label: 'PNN50',
                    data: pnn50Data,
                    borderColor: '#dc3545',
                    fill: false,
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { position: 'top' }
            },
            scales: {
                y: { beginAtZero: true }
            }
        }
    });
});