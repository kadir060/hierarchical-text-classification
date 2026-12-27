// Executed only in the active Colab output. No relay or public listener.
(() => {
  const origin = 'http://127.0.0.1:8000'
  const root = document.createElement('div')
  const launch = document.createElement('button')
  const stop = document.createElement('button')
  const code = document.createElement('strong')
  const status = document.createElement('p')
  launch.textContent = 'Strata’yı aç'
  stop.textContent = 'Bağlantıyı kes'
  for (const b of [launch,stop]) b.style.cssText='padding:10px 16px;border:0;background:#6245e5;color:white;border-radius:8px;margin:6px;cursor:pointer'
  root.append(launch,stop,code,status)
  element.appendChild(root)
  let timer, expiry, port, busy=false
  function close(){
    clearInterval(timer); clearTimeout(expiry)
    if(port){port.postMessage({type:'end'});port.close();port=null}
    code.textContent=''
    status.textContent='Bağlantı kapalı.'
  }
  stop.onclick=close
  launch.onclick=()=>{
    close()
    const popup=window.open(origin+'/#classify','_blank')
    if(!popup){status.textContent='Açılır pencere engellendi. İzin ver veya notebook test hücresini kullan.';return}
    const pin=Array.from(crypto.getRandomValues(new Uint8Array(8)),x=>x.toString(16).padStart(2,'0')).join('')
    code.textContent=' Eşleşme kodu: '+pin
    status.textContent='İki dakika içinde kodu yerel Strata penceresine gir.'
    // Transfer only to the exact local origin. Repeat the offer until the UI is ready.
    const ready=e=>{
      if(e.source!==popup || e.origin!==origin || e.data!=='strata-ready-v1')return
      clearInterval(timer);window.removeEventListener('message',ready)
      const channel=new MessageChannel()
      const p=port=channel.port1
      let paired=false
      p.onmessage=async ({data})=>{
        if(p!==port)return
        if(data.type==='end'){close();return}
        if(!paired){
          if(data.type!=='pair'||data.pin!==pin){close();return}
          paired=true;clearTimeout(expiry);code.textContent=''
          status.textContent='Strata bağlı. Bu sekmeyi açık tut.'
          p.postMessage({type:'connected'})
          return
        }
        if(data.type==='ping'){p.postMessage({type:'pong'});return}
        if(data.type!=='predict'||busy)return
        busy=true
        try{
          const answer=await google.colab.kernel.invokeFunction('strata.predict',[data.name,data.text,data.policy],{})
          const result=answer.data['application/json']
          if(!result)throw Error()
          p.postMessage({id:data.id,result})
        }catch{
          p.postMessage({id:data.id,result:{error:'Colab request failed. Check the runtime and reconnect.'}})
        }finally{busy=false}
      }
      popup.postMessage('strata-port-v1',origin,[channel.port2])
    }
    window.addEventListener('message',ready)
    timer=setInterval(()=>{
      if(popup.closed){close();return}
      popup.postMessage('strata-offer-v1',origin)
    },500)
    expiry=setTimeout(close,120000)
    const cleanup=setInterval(()=>{
      if(!code.textContent||code.textContent.indexOf(pin)<0){
        window.removeEventListener('message',ready);clearInterval(cleanup)
      }
    },500)
  }
})()
