class ClasificadorCNN:
    def __init__(self, umbral_confianza=0.7):
        self.umbral_confianza = umbral_confianza
        self.cnn = CNN_DesdeCero(input_shape=(64, 64, 3), num_classes=5)
    
    def predecir(self, X):
        # Forward pass
        probabilidades = self.cnn.forward(X)
        
        # Encontrar máxima probabilidad y su índice
        max_prob = np.max(probabilidades, axis=1)
        clase_predicha = np.argmax(probabilidades, axis=1)
        
        # Aplicar estrategia "ninguna de las anteriores"
        resultados = []
        for i in range(len(X)):
            if max_prob[i] > self.umbral_confianza and clase_predicha[i] < 5:
                # Pertenece a una de las 5 clases
                resultados.append({
                    'clase': clase_predicha[i],
                    'confianza': max_prob[i],
                    'es_nueva': False
                })
            else:
                # No pertenece a ninguna clase conocida
                resultados.append({
                    'clase': -1,  # Representa "ninguna"
                    'confianza': max_prob[i], 
                    'es_nueva': True
                })
        
        return resultados
    
    def justificar_estrategia(self):
        """
        JUSTIFICACIÓN DE LA ESTRATEGIA:
        
        - UMBRAL DE CONFIANZA (0.7): 
          * Si ninguna probabilidad supera 70%, se considera "ninguna"
          * Balance entre sensibilidad y especificidad
          * Evita clasificaciones con baja confianza
        
        - CLASE 6 EN SOFTMAX:
          * No usamos clase adicional en softmax
          * Mejor: usar las 5 clases + umbral
          * Más intuitivo y fácil de ajustar
        """
        return {
            'estrategia': 'Umbral de confianza',
            'umbral': self.umbral_confianza,
            'justificacion': 'Clasifica como "ninguna" cuando la confianza máxima es menor al 70%'
        }