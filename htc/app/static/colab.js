// Only a dedicated popup may accept pairing. No credentials in URLs or browser storage.
const colab = (() => {
  let port=null, connected=false, pending=null, timer, last, expiry
  function disconnect(reason='Disconnected from Colab'){
    clearInterval(timer);clearTimeout(expiry)
    if(port){port.postMessage({type:'end'});port.close()}
    port=null;connected=false
    if(pending){pending.reject(Error(reason));pending=null}
    $('pair').replaceChildren(note(reason))
    if(tab==='classify')inference()
  }
  function receive({data}){
    last=Date.now()
    if(data.type==='end')return disconnect('Pairing expired, incorrect code or closed Colab session.')
    if(data.type==='connected'){
      connected=true
      $('pair').replaceChildren(div('row',div('pill','Colab linked'),button('Disconnect',()=>disconnect())))
      timer=setInterval(()=>{
        if(!pending&&Date.now()-last>90000)return disconnect('Colab stopped responding. Reconnect from the notebook.')
        port.postMessage({type:'ping'})
      },15000)
      inference()
    }else if(pending&&pending.id===data.id){
      clearTimeout(expiry)
      const job=pending;pending=null
      if(data.result.error)job.reject(Error(data.result.error))
      else job.resolve(data.result)
    }
  }
  window.addEventListener('message',e=>{
    if(port||!window.opener||e.source!==window.opener)return
    if(!/^https:\/\/(?:[a-z0-9.-]+\.googleusercontent\.com|colab\.research\.google\.com)$/.test(e.origin))return
    if(e.data==='strata-offer-v1'){e.source.postMessage('strata-ready-v1',e.origin);return}
    if(e.data!=='strata-port-v1'||e.ports.length!==1)return
    port=e.ports[0];port.onmessage=receive
    $('engine').selectedIndex=1
    const input=el('input',{type:'password',placeholder:'16-character code',maxLength:16,autocomplete:'off',ariaLabel:'Colab pairing code'})
    const submit=button('Pair with Colab',()=>{
      if(!/^[0-9a-f]{16}$/.test(input.value.trim())){input.focus();return}
      port.postMessage({type:'pair',pin:input.value.trim()});input.value='';submit.disabled=true
    },'primary')
    input.onkeydown=e=>{if(e.key==='Enter')submit.click()}
    $('pair').replaceChildren(card(h('Connect this tab to your notebook'),note('Use only the code in your own Colab output. Submitted text will be processed on that GPU.'),div('row',input,submit)))
    inference()
  })
  window.addEventListener('pagehide',()=>{if(port)disconnect()})
  function run(name,text,policy){
    return new Promise((resolve,reject)=>{
      if(!connected||pending)return reject(Error('Check the Colab connection or wait for the active request.'))
      const id=crypto.randomUUID()
      pending={id,resolve,reject}
      expiry=setTimeout(()=>disconnect('Request timed out. Check Colab before retrying.'),600000)
      port.postMessage({type:'predict',id,name,text,policy})
    })
  }
  return {run,get ready(){return connected}}
})()
