document.addEventListener('DOMContentLoaded', () => {
    const chartElement = document.getElementById('chart');

    if (!chartElement) {
        console.error('Canvas element not found');
        return;
    }

    const ctx = chartElement.getContext('2d');

    const gradient = ctx.createLinearGradient(0, 0, 0, 80);
    gradient.addColorStop(0, 'rgba(255, 255, 255, 0.9)');
    gradient.addColorStop(1, 'rgba(255, 255, 255, 0.2)');

    const forecastItems = document.querySelectorAll('.forecast-item');
    const temps = [];
    const times = [];

    forecastItems.forEach(item => {
        const time = item.querySelector('.forecast-time')?.textContent;
        const temp = item.querySelector('.forecast-temperature')?.textContent;

        if (time && temp) {
            times.push(time);
            temps.push(parseFloat(temp));
        }
    });

    if (temps.length === 0 || times.length === 0) {
        console.error('Forecast data missing');
        return;
    }

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: times,
            datasets: [
                {
                    data: temps,
                    borderColor: gradient,
                    fill: false,
                    tension: 0.45,
                    borderWidth: 2,
                    pointRadius: 0,
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                x: {
                    display: false,
                    grid: {
                        display: false
                    }
                },
                y: {
                    display: false,
                    grid: {
                        display: false
                    }
                }
            },

            animation: {
                duration: 900,
                easing: 'easeOutQuart'
            }
        }
    });
});
